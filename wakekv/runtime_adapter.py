"""Bridge WakeKV residency to FlexiCache transfer primitives.

At runtime there is no oracle top-64: a ``DemandDetector`` scores
CPU-resident pages from the current query and key summaries, then the
``TransferManager`` moves candidates under the GPU pool cap.

Logical residency in the controller is updated only for pages that are
actually in the physical ``KvPool`` after transfers (and first-touch admits).

Production throughput/accuracy numbers still come from the FlexiCache
config shim (``wakekv.flexicache_shim``): zero dense heads + rerank
cadence. This adapter is the detector+pool prototype and is not yet
wired into the FlexiCache attention path; do not treat pressure-sweep
``reactive`` cells as exercising ``WakeKVRuntime``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from wakekv.demand_detector import detect_quest, detect_previous_demand
from wakekv.kv_pool import KvPool
from wakekv.reactive_controller import ReactiveController
from wakekv.transfer_manager import TransferManager


@dataclass
class RuntimeConfig:
    n_units: int
    budget: int
    pool_capacity: int
    page_bytes: int
    fetch_candidates: int = 16
    detector: str = "quest"  # quest | previous_demand
    demotion: str = "offload"


@dataclass
class WakeKVRuntime:
    cfg: RuntimeConfig
    controller: ReactiveController = field(init=False)
    pool: KvPool = field(init=False)
    transfers: TransferManager = field(init=False)
    kmin: dict[int, dict[int, np.ndarray]] = field(default_factory=dict)
    kmax: dict[int, dict[int, np.ndarray]] = field(default_factory=dict)
    last_wanted: dict[int, set[int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.controller = ReactiveController(
            self.cfg.n_units, self.cfg.budget, demotion=self.cfg.demotion
        )
        self.pool = KvPool(self.cfg.pool_capacity)
        self.transfers = TransferManager(self.pool, self.cfg.page_bytes)

    def bind_flexicache(self, reload_h2d: Callable[..., Any], free_d2h: Callable[..., Any]) -> None:
        self.transfers.bind_flexicache(reload_h2d, free_d2h)

    def update_extrema(self, unit: int, page: int, kmin: np.ndarray, kmax: np.ndarray) -> None:
        self.kmin.setdefault(unit, {})[page] = kmin
        self.kmax.setdefault(unit, {})[page] = kmax

    def _pool_pages(self, unit: int) -> set[int]:
        return {p for (u, p) in self.pool.resident if u == unit}

    def step(
        self,
        step: int,
        queries: dict[int, np.ndarray],
        oracle_wanted: dict[int, set[int]] | None = None,
    ) -> dict:
        """One decode step. ``oracle_wanted`` is for tests only; production
        leaves it None and uses the detector over CPU pages."""
        self.controller.begin_step(step)
        fetched_all: list[tuple[int, int]] = []
        before_res = [self.controller.resident_pages(u) for u in range(self.cfg.n_units)]
        for unit in range(self.cfg.n_units):
            # Repair controller/pool desync before scoring.
            for p in list(self.controller.resident_pages(unit)):
                if (unit, p) not in self.pool.resident:
                    del self.controller._resident[unit][p]
                    self.controller._reservoir[unit].add(p)

            cpu = self.controller.reservoir_pages(unit)
            gpu = self.controller.resident_pages(unit)
            if oracle_wanted is not None:
                wanted = oracle_wanted.get(unit, set())
            else:
                wanted = self._detect(unit, queries.get(unit), cpu)

            need = [p for p in wanted if p in cpu][: self.cfg.fetch_candidates]
            moved = self.transfers.fetch_batch([(unit, p) for p in need])
            fetched_all.extend(moved)

            # First-touch pages must land in the pool before becoming resident.
            destroyed = self.controller.destroyed_pages(unit)
            first = wanted - gpu - cpu - destroyed
            for p in first:
                if self.pool.can_admit(1) and self.pool.admit(unit, p) is not None:
                    continue
                # Capacity full: left out of phys → counted as miss below.

            phys = self._pool_pages(unit)
            self.controller.on_unit_physical(unit, wanted, phys)
            self.last_wanted[unit] = wanted
        self.controller.end_step()
        # Sync pool to controller: anything not logically resident leaves GPU.
        demote: list[tuple[int, int]] = []
        demote_set: set[tuple[int, int]] = set()
        for unit in range(self.cfg.n_units):
            after = self.controller.resident_pages(unit)
            for page in (before_res[unit] - after) | (self._pool_pages(unit) - after):
                key = (unit, page)
                if key in demote_set:
                    continue
                demote_set.add(key)
                demote.append(key)
        self.transfers.end_attention(fetched_all)
        self.transfers.demote_batch(demote)
        return {
            "fetched": len(fetched_all),
            "demoted": len(demote),
            "resident": self.pool.occupancy,
            "miss_rate": self.controller.stats.as_dict()["miss_rate"],
            "transfer_stats": self.transfers.stats.__dict__.copy(),
        }

    def _detect(self, unit: int, q: np.ndarray | None, cpu: set[int]) -> set[int]:
        if not cpu:
            return set()
        if self.cfg.detector == "previous_demand" or q is None:
            return detect_previous_demand(
                self.last_wanted.get(unit, set()), cpu, self.cfg.fetch_candidates
            ).selected
        return detect_quest(
            q,
            self.kmin.get(unit, {}),
            self.kmax.get(unit, {}),
            cpu,
            self.cfg.fetch_candidates,
        ).selected
