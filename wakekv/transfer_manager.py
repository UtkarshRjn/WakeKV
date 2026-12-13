"""Async H2D / D2H page transfers with in-flight protection.

Designed to wrap FlexiCache's ``reload_kv_cache_h2d`` /
``free_pages_decode_phase`` without forking kernels. Pure-Python bookkeeping
runs without CUDA; when torch.cuda is available, completion events are
recorded and synchronized before pages leave the in-flight set.

Note: the production FlexiCache path still uses the config shim
(``wakekv.flexicache_shim``), not this TransferManager. This module is the
standalone runtime-adapter prototype; wire it into FlexiCache attention
before treating transfer stalls as measured hardware latency.

CUDA caveat: completion events are recorded on the *current* stream at
``record()`` time. If a bound H2D/D2H callback enqueues work on a different
stream, synchronizing these events does not prove that transfer finished.
Pass callbacks that use the default stream, or record/wait on the callback's
stream, before claiming hardware-accurate stall times. Not required for
camera-ready numbers that use the FlexiCache shim path only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from wakekv.kv_pool import KvPool


@dataclass
class TransferStats:
    h2d_pages: int = 0
    d2h_pages: int = 0
    h2d_bytes: int = 0
    d2h_bytes: int = 0
    batches: int = 0
    cuda_syncs: int = 0


@dataclass
class TransferManager:
    pool: KvPool
    page_bytes: int
    pinned: dict[tuple[int, int], Any] = field(default_factory=dict)
    stats: TransferStats = field(default_factory=TransferStats)
    _h2d: Callable[..., Any] | None = None
    _d2h: Callable[..., Any] | None = None
    _events: list[Any] = field(default_factory=list)
    _cuda: Any | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        try:
            import torch

            self._cuda = torch.cuda if torch.cuda.is_available() else None
        except Exception:
            self._cuda = None

    def bind_flexicache(
        self,
        reload_h2d: Callable[..., Any],
        free_d2h: Callable[..., Any],
    ) -> None:
        self._h2d = reload_h2d
        self._d2h = free_d2h

    def pin_host(self, unit: int, page: int, tensor: Any) -> None:
        self.pinned[(unit, page)] = tensor

    def _record_event(self, stream: Any | None = None) -> None:
        """Record a completion event on ``stream`` (default: current stream)."""
        if self._cuda is None:
            return
        ev = self._cuda.Event()
        if stream is not None:
            ev.record(stream)
        else:
            ev.record()
        self._events.append(ev)

    def sync(self) -> None:
        """Block until all recorded CUDA transfer events complete."""
        if not self._events:
            return
        for ev in self._events:
            ev.synchronize()
        self._events.clear()
        self.stats.cuda_syncs += 1

    def fetch_batch(self, pages: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """Admit and H2D-fetch a batch. Returns pages that actually moved.

        In-flight bits clear only after CUDA completion (when CUDA is present),
        so the pool does not treat a page as resident before the copy finishes.
        """
        moved = []
        pending = []
        for unit, page in pages:
            key = (unit, page)
            if key in self.pool.resident:
                continue
            if not self.pool.can_admit(1):
                break
            self.pool.mark_in_flight(unit, page)
            pending.append((unit, page))
        for unit, page in pending:
            slot = self.pool.admit(unit, page)
            if slot is None:
                self.pool.clear_in_flight(unit, page)
                continue
            if self._h2d is not None:
                self._h2d(unit=unit, page=page, slot=slot)
                self._record_event()
            moved.append((unit, page))
            self.stats.h2d_pages += 1
            self.stats.h2d_bytes += self.page_bytes
        # Wait for H2D before clearing in-flight / protecting for attention.
        self.sync()
        for unit, page in moved:
            self.pool.clear_in_flight(unit, page)
            self.pool.protect(unit, page)
        if moved:
            self.stats.batches += 1
        return moved

    def demote_batch(self, pages: list[tuple[int, int]]) -> list[tuple[int, int]]:
        moved = []
        for unit, page in pages:
            key = (unit, page)
            if key in self.pool.protected or key in self.pool.in_flight:
                continue
            if key not in self.pool.resident:
                continue
            self.pool.mark_in_flight(unit, page)
            if self._d2h is not None:
                self._d2h(unit=unit, page=page)
                self._record_event()
            moved.append((unit, page))
            self.stats.d2h_pages += 1
            self.stats.d2h_bytes += self.page_bytes
        self.sync()
        for unit, page in moved:
            self.pool.clear_in_flight(unit, page)
            self.pool.release(unit, page)
        if moved:
            self.stats.batches += 1
        return moved

    def end_attention(self, pages: list[tuple[int, int]]) -> None:
        for unit, page in pages:
            self.pool.unprotect(unit, page)
