"""Tests for GQA-aware physical residency."""

from __future__ import annotations

from wakekv.physical_residency import (
    PhysicalSimStats,
    aggregate_stream_to_physical,
    average_physical_stats,
    kv_bytes,
    matched_memory_wins,
    matched_memory_wins_per_trajectory,
    query_to_kv_map,
    simulate_physical,
)
from wakekv.residency import SimStats


def test_query_to_kv_map_mistral_style():
    # 32 Q heads, 8 KV heads → groups of 4
    m = query_to_kv_map(32, 8)
    assert len(m) == 32
    assert m[0] == 0 and m[3] == 0 and m[4] == 1
    assert m[31] == 7


def test_aggregate_unions_query_groups():
    # 1 layer, 4 Q, 2 KV. Step0: q0 wants {1}, q1 wants {2} → kv0={1,2}
    stream = [[frozenset({1}), frozenset({2}), frozenset({3}), frozenset()]]
    phys, n = aggregate_stream_to_physical(stream, n_layers=1, n_q_heads=4, n_kv_heads=2)
    assert n == 2
    assert phys[0][0] == frozenset({1, 2})
    assert phys[0][1] == frozenset({3})


def test_kv_bytes_formula():
    # 2 * P * d * b * pages
    assert kv_bytes(10, page_tokens=16, head_dim=128, dtype_bytes=2) == 2 * 16 * 128 * 2 * 10


def test_simulate_physical_reactive_misses_less_or_equal_evict():
    # Synthetic stream: revisit old pages after eviction pressure.
    stream = []
    for t in range(20):
        # alternate between page sets that force churn
        wanted = frozenset({t % 8, (t + 1) % 8, (t + 2) % 8})
        stream.append([wanted, wanted, wanted, wanted])  # 1 layer, 4 Q, will map to 2 KV
    react = simulate_physical(
        stream, n_layers=1, n_q_heads=4, n_kv_heads=2, policy="reactive", budget=2,
        page_tokens=16, head_dim=64,
    )
    evict = simulate_physical(
        stream, n_layers=1, n_q_heads=4, n_kv_heads=2, policy="evict", budget=2,
        page_tokens=16, head_dim=64,
    )
    assert react.logical.miss_rate <= evict.logical.miss_rate + 1e-9
    assert react.peak_kv_bytes() > 0


def _fake_row(policy: str, budget: int, peak_pages: int, miss: float) -> PhysicalSimStats:
    total = 100
    logical = SimStats(
        policy=policy,
        budget=budget,
        steps=10,
        total_accesses=total,
        misses=int(round(miss * total)),
        fetches=0,
        stall_steps=0,
        resident_page_steps=peak_pages * 10,
        peak_resident_pages=peak_pages,
    )
    return PhysicalSimStats(
        policy=policy,
        budget=budget,
        logical=logical,
        n_physical_units=1,
        page_tokens=16,
        head_dim=64,
        mean_resident_pages=float(peak_pages),
        peak_resident_pages=peak_pages,
    )


def test_matched_memory_wins_interpolates_not_nearest():
    # Baseline at 150 pages. Challenger only has 100 (miss=0.40) and 200 (miss=0.10).
    # Nearest would pick 100 or 200; equal-memory interp at 150 must be 0.25.
    rows = [
        _fake_row("frozen", 4, 150, 0.30),
        _fake_row("reactive", 2, 100, 0.40),
        _fake_row("reactive", 8, 200, 0.10),
    ]
    out = matched_memory_wins(rows, "frozen", "reactive")
    assert out["wins"] == 1
    assert out["losses"] == 0
    assert abs(out["details"][0]["challenger_miss"] - 0.25) < 1e-9
    assert out["details"][0]["outcome"] == "win"


def test_average_physical_stats_before_matched_memory():
    # Two trajectories at the same budgets; averaging first must not mix
    # peaks across budgets into one frontier the way flat.extend(sts) did.
    traj_a = [
        _fake_row("frozen", 4, 100, 0.40),
        _fake_row("reactive", 2, 50, 0.50),
        _fake_row("reactive", 8, 150, 0.10),
    ]
    traj_b = [
        _fake_row("frozen", 4, 200, 0.20),
        _fake_row("reactive", 2, 150, 0.30),
        _fake_row("reactive", 8, 250, 0.05),
    ]
    by_key: dict = {}
    for rows in (traj_a, traj_b):
        for r in rows:
            by_key.setdefault((r.policy, r.budget), []).append(r)
    averaged = [average_physical_stats(sts) for sts in by_key.values()]
    # Mean frozen peak pages = 150; reactive frontier at 100 and 200 → miss 0.175.
    out = matched_memory_wins(averaged, "frozen", "reactive")
    assert out["wins"] + out["ties"] + out["losses"] + out["skipped"] == 1
    frozen = next(r for r in averaged if r.policy == "frozen")
    assert frozen.peak_resident_pages == 150.0
    # Float miss rates are preserved (not quantized to 1/1000).
    assert abs(frozen.miss_rate - 0.30) < 1e-12

    per = matched_memory_wins_per_trajectory([traj_a, traj_b], "frozen", "reactive")
    assert per["n_trajectories"] == 2
    assert per["wins"] + per["ties"] + per["losses"] + per["skipped"] >= 2


def test_aggregate_preserves_fine_miss_rates():
    # Use large access counts so SimStats can represent 1e-4-scale rates.
    def fine(miss: float) -> PhysicalSimStats:
        total = 100_000
        logical = SimStats(
            policy="frozen",
            budget=4,
            steps=10,
            total_accesses=total,
            misses=int(round(miss * total)),
            fetches=0,
            stall_steps=0,
            resident_page_steps=1000,
            peak_resident_pages=100,
        )
        return PhysicalSimStats(
            policy="frozen",
            budget=4,
            logical=logical,
            n_physical_units=1,
            page_tokens=16,
            head_dim=64,
            mean_resident_pages=100.0,
            peak_resident_pages=100,
        )

    avg = average_physical_stats([fine(0.0001), fine(0.0004)])
    assert abs(avg.miss_rate - 0.00025) < 1e-12
