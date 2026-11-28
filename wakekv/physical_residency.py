"""GQA-aware physical KV residency accounting.

Independent query heads overcount storage under grouped-query attention.
For each physical KV head ``g``, aggregate demand across its query group:

    D_{t,g} = union_{h in G(g)} D_{t,h}

Physical KV bytes:

    M_KV = 2 * P * d_head * b * sum_{l,g} |S_{l,g}|

where P is tokens/page, b is bytes/scalar, and the leading 2 accounts for
keys and values.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from wakekv.reactive_controller import ReactiveController
from wakekv.residency import SimStats, Stream, simulate_frozen, simulate_full


def query_to_kv_map(n_q_heads: int, n_kv_heads: int) -> list[int]:
    """Map each query head index to its KV group index within a layer."""
    if n_kv_heads <= 0 or n_q_heads <= 0:
        raise ValueError("head counts must be positive")
    if n_q_heads % n_kv_heads != 0:
        raise ValueError(f"n_q_heads={n_q_heads} not divisible by n_kv_heads={n_kv_heads}")
    group = n_q_heads // n_kv_heads
    return [h // group for h in range(n_q_heads)]


def aggregate_stream_to_physical(
    stream: Stream,
    n_layers: int,
    n_q_heads: int,
    n_kv_heads: int,
) -> tuple[Stream, int]:
    """Collapse per-query-head demand into per-KV-head unions.

    Input stream units are layer-major query heads (L * H_q).
    Output stream units are layer-major KV heads (L * H_kv).
    """
    q2kv = query_to_kv_map(n_q_heads, n_kv_heads)
    n_phys = n_layers * n_kv_heads
    out: Stream = []
    for row in stream:
        if len(row) != n_layers * n_q_heads:
            raise ValueError(
                f"stream row has {len(row)} units, expected {n_layers * n_q_heads}"
            )
        phys: list[set[int]] = [set() for _ in range(n_phys)]
        for layer in range(n_layers):
            for qh in range(n_q_heads):
                unit = layer * n_q_heads + qh
                g = layer * n_kv_heads + q2kv[qh]
                phys[g] |= set(row[unit])
        out.append([frozenset(s) for s in phys])
    return out, n_phys


def kv_bytes(
    n_resident_pages: int,
    page_tokens: int,
    head_dim: int,
    dtype_bytes: int = 2,
) -> int:
    """M_KV for a snapshot: 2 * P * d * b * |S|."""
    return 2 * page_tokens * head_dim * dtype_bytes * n_resident_pages


@dataclass
class PhysicalSimStats:
    policy: str
    budget: int | None
    logical: SimStats
    n_physical_units: int
    page_tokens: int
    head_dim: int
    dtype_bytes: int = 2
    compulsory_admissions: int = 0
    reloads: int = 0
    peak_pages_before_trim: int = 0
    peak_reservoir_pages: int = 0
    mean_resident_pages: float = 0.0
    peak_resident_pages: int = 0

    def peak_kv_bytes(self) -> int:
        return kv_bytes(
            self.peak_resident_pages, self.page_tokens, self.head_dim, self.dtype_bytes
        )

    def mean_kv_bytes(self) -> float:
        return float(
            kv_bytes(
                int(round(self.mean_resident_pages)),
                self.page_tokens,
                self.head_dim,
                self.dtype_bytes,
            )
        )

    def as_row(self) -> dict:
        base = self.logical.as_row()
        base.update({
            "n_physical_units": self.n_physical_units,
            "compulsory_admissions": self.compulsory_admissions,
            "reloads": self.reloads,
            "peak_pages_before_trim": self.peak_pages_before_trim,
            "peak_reservoir_pages": self.peak_reservoir_pages,
            "peak_kv_bytes": self.peak_kv_bytes(),
            "mean_kv_bytes": self.mean_kv_bytes(),
            "page_tokens": self.page_tokens,
            "head_dim": self.head_dim,
            "dtype_bytes": self.dtype_bytes,
        })
        return base


def _account_reactive(
    stream: Stream,
    n_units: int,
    budget: int,
    demotion: str,
    page_tokens: int,
    head_dim: int,
    dtype_bytes: int,
) -> PhysicalSimStats:
    ctrl = ReactiveController(n_units, budget, demotion=demotion)
    compulsory = reloads = 0
    peak_before = 0
    peak_res = 0
    seen: list[set[int]] = [set() for _ in range(n_units)]
    for t, row in enumerate(stream):
        ctrl.begin_step(t)
        before = 0
        for u, wanted in enumerate(row):
            for p in wanted:
                if p not in seen[u]:
                    compulsory += 1
                    seen[u].add(p)
                elif p not in ctrl.resident_pages(u):
                    reloads += 1
            ctrl.on_unit_lru(u, set(wanted))
            before += len(ctrl.resident_pages(u)) + max(0, len(wanted) - budget)
        peak_before = max(peak_before, before)
        peak_res = max(peak_res, sum(len(ctrl.reservoir_pages(u)) for u in range(n_units)))
        ctrl.end_step()
    s = ctrl.stats
    logical = SimStats(
        policy="reactive" if demotion == "offload" else "evict",
        budget=budget,
        steps=s.steps,
        total_accesses=s.total_wanted,
        misses=s.total_misses,
        fetches=s.total_fetches,
        stall_steps=s.stall_steps,
        resident_page_steps=s.resident_page_steps,
        peak_resident_pages=s.peak_resident_pages,
    )
    return PhysicalSimStats(
        policy=logical.policy,
        budget=budget,
        logical=logical,
        n_physical_units=n_units,
        page_tokens=page_tokens,
        head_dim=head_dim,
        dtype_bytes=dtype_bytes,
        compulsory_admissions=compulsory,
        reloads=reloads,
        peak_pages_before_trim=peak_before,
        peak_reservoir_pages=peak_res,
        mean_resident_pages=logical.mean_resident_pages,
        peak_resident_pages=logical.peak_resident_pages,
    )


def simulate_physical(
    stream: Stream,
    n_layers: int,
    n_q_heads: int,
    n_kv_heads: int,
    policy: str,
    budget: int | None,
    page_tokens: int = 16,
    head_dim: int = 128,
    dtype_bytes: int = 2,
    unstable_frac: float = 0.25,
    unstable: set[int] | None = None,
) -> PhysicalSimStats:
    """Run a policy on the GQA-aggregated physical stream."""
    phys, n_phys = aggregate_stream_to_physical(stream, n_layers, n_q_heads, n_kv_heads)
    if policy == "full":
        logical = simulate_full(phys, n_phys)
        return PhysicalSimStats(
            policy="full",
            budget=None,
            logical=logical,
            n_physical_units=n_phys,
            page_tokens=page_tokens,
            head_dim=head_dim,
            dtype_bytes=dtype_bytes,
            mean_resident_pages=logical.mean_resident_pages,
            peak_resident_pages=logical.peak_resident_pages,
        )
    if policy == "reactive":
        return _account_reactive(
            phys, n_phys, int(budget), "offload", page_tokens, head_dim, dtype_bytes
        )
    if policy == "evict":
        return _account_reactive(
            phys, n_phys, int(budget), "evict", page_tokens, head_dim, dtype_bytes
        )
    if policy == "frozen":
        if unstable is not None:
            # Remap query-head unstable labels to KV groups: a KV head is
            # unstable if any of its query heads is.
            q2kv = query_to_kv_map(n_q_heads, n_kv_heads)
            phys_unstable: set[int] = set()
            for layer in range(n_layers):
                for qh in range(n_q_heads):
                    unit = layer * n_q_heads + qh
                    if unit in unstable:
                        phys_unstable.add(layer * n_kv_heads + q2kv[qh])
            unstable = phys_unstable
        logical = simulate_frozen(
            phys, n_phys, int(budget), unstable_frac=unstable_frac, unstable=unstable
        )
        return PhysicalSimStats(
            policy="frozen",
            budget=budget,
            logical=logical,
            n_physical_units=n_phys,
            page_tokens=page_tokens,
            head_dim=head_dim,
            dtype_bytes=dtype_bytes,
            mean_resident_pages=logical.mean_resident_pages,
            peak_resident_pages=logical.peak_resident_pages,
        )
    raise ValueError(f"unknown policy {policy!r}")


def _interp_miss_at_bytes(
    front: list[tuple[float, float]], mem: float
) -> float | None:
    """Piecewise-linear miss rate on a sorted (bytes, miss) Pareto front."""
    if not front:
        return None
    for (m0, r0), (m1, r1) in zip(front, front[1:]):
        if m0 <= mem <= m1:
            if m1 == m0:
                return r0
            return r0 + (mem - m0) / (m1 - m0) * (r1 - r0)
    return None


@dataclass
class AggregateOpPoint:
    """Floating-point operating point for matched-memory comparisons.

    Avoids re-quantizing mean miss rates through integer ``SimStats`` counters.
    ``peak_resident_pages`` may be fractional (mean across trajectories).
    """

    policy: str
    budget: int | None
    miss_rate: float
    mean_resident_pages: float
    peak_resident_pages: float
    page_tokens: int
    head_dim: int
    dtype_bytes: int = 2
    compulsory_admissions: float = 0.0
    reloads: float = 0.0
    n_physical_units: int = 0

    def peak_kv_bytes(self) -> float:
        return float(
            2
            * self.page_tokens
            * self.head_dim
            * self.dtype_bytes
            * self.peak_resident_pages
        )


def average_physical_stats(rows: list[PhysicalSimStats]) -> AggregateOpPoint:
    """Mean miss rate / memory over trajectories that share policy and budget.

    Builds one floating-point operating point so matched-memory interpolation
    is not polluted by mixing per-trajectory peaks, and does not round miss
    rates through synthetic integer access counts.
    """
    if not rows:
        raise ValueError("average_physical_stats requires at least one row")
    pol = rows[0].policy
    budget = rows[0].budget
    if any(r.policy != pol or r.budget != budget for r in rows):
        raise ValueError("all rows must share policy and budget")
    r0 = rows[0]
    return AggregateOpPoint(
        policy=pol,
        budget=budget,
        miss_rate=float(np.mean([r.logical.miss_rate for r in rows])),
        mean_resident_pages=float(np.mean([r.mean_resident_pages for r in rows])),
        peak_resident_pages=float(np.mean([r.peak_resident_pages for r in rows])),
        page_tokens=r0.page_tokens,
        head_dim=r0.head_dim,
        dtype_bytes=r0.dtype_bytes,
        compulsory_admissions=float(np.mean([r.compulsory_admissions for r in rows])),
        reloads=float(np.mean([r.reloads for r in rows])),
        n_physical_units=r0.n_physical_units,
    )


def _op_miss_rate(row: PhysicalSimStats | AggregateOpPoint) -> float:
    if isinstance(row, AggregateOpPoint):
        return row.miss_rate
    return float(row.logical.miss_rate)


def _op_peak_bytes(row: PhysicalSimStats | AggregateOpPoint) -> float:
    return float(row.peak_kv_bytes())


def matched_memory_wins(
    rows: list[PhysicalSimStats | AggregateOpPoint],
    baseline: str = "frozen",
    challenger: str = "reactive",
) -> dict:
    """Compare challenger vs baseline at equal peak KV bytes via interpolation.

    ``rows`` must be one operating point per (policy, budget) — typically the
    output of ``average_physical_stats`` over trajectories. Do not pass raw
    per-trajectory rows from multiple workloads into a shared frontier.

    For each baseline operating point, interpolate the challenger's miss rate
    on its (peak_bytes, miss) frontier at the baseline's peak bytes. Points
    outside the challenger's memory range are skipped (not nearest-neighbor).
    """
    base = [r for r in rows if r.policy == baseline]
    chal = [r for r in rows if r.policy == challenger]
    front = sorted((_op_peak_bytes(c), _op_miss_rate(c)) for c in chal)
    wins = ties = losses = skipped = 0
    details = []
    for b in base:
        target = _op_peak_bytes(b)
        chal_miss = _interp_miss_at_bytes(front, target)
        if chal_miss is None:
            skipped += 1
            details.append({
                "baseline_budget": b.budget,
                "baseline_bytes": target,
                "baseline_miss": _op_miss_rate(b),
                "challenger_miss": None,
                "outcome": "skipped_out_of_range",
            })
            continue
        base_miss = _op_miss_rate(b)
        if chal_miss < base_miss:
            wins += 1
            outcome = "win"
        elif chal_miss > base_miss:
            losses += 1
            outcome = "loss"
        else:
            ties += 1
            outcome = "tie"
        details.append({
            "baseline_budget": b.budget,
            "baseline_bytes": target,
            "baseline_miss": base_miss,
            "challenger_miss": chal_miss,
            "outcome": outcome,
        })
    return {
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "skipped": skipped,
        "details": details,
    }


def matched_memory_wins_per_trajectory(
    trajectories: list[list[PhysicalSimStats]],
    baseline: str = "frozen",
    challenger: str = "reactive",
) -> dict:
    """Compare each trajectory's own frontier, then sum win/tie/loss counts."""
    wins = ties = losses = skipped = 0
    details = []
    for i, rows in enumerate(trajectories):
        out = matched_memory_wins(rows, baseline, challenger)
        wins += out["wins"]
        ties += out["ties"]
        losses += out["losses"]
        skipped += out["skipped"]
        for d in out["details"]:
            details.append({"trajectory": i, **d})
    return {
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "skipped": skipped,
        "details": details,
        "n_trajectories": len(trajectories),
    }
