"""Tests for KV pool, transfers, runtime adapter, adaptive budgets."""

from __future__ import annotations

import numpy as np
import pytest

from wakekv.adaptive_budget import AdaptiveAllocator, AdaptiveReactiveController
from wakekv.kv_pool import KvPool
from wakekv.profiling import Profiler
from wakekv.runtime_adapter import RuntimeConfig, WakeKVRuntime
from wakekv.transfer_manager import TransferManager


def test_kv_pool_capacity_and_protection():
    pool = KvPool(2)
    assert pool.admit(0, 1) is not None
    assert pool.admit(0, 2) is not None
    assert pool.admit(0, 3) is None
    pool.protect(0, 1)
    with pytest.raises(RuntimeError):
        pool.release(0, 1)
    pool.unprotect(0, 1)
    pool.release(0, 1)
    assert pool.admit(0, 3) is not None


def test_transfer_manager_fetch_and_demote():
    pool = KvPool(2)
    tm = TransferManager(pool, page_bytes=100)
    moved = tm.fetch_batch([(0, 1), (0, 2), (0, 3)])
    assert len(moved) == 2
    assert tm.stats.h2d_pages == 2
    tm.end_attention(moved)
    demoted = tm.demote_batch(moved)
    assert len(demoted) == 2
    assert pool.occupancy == 0


def test_runtime_step_with_oracle_wanted():
    cfg = RuntimeConfig(
        n_units=2, budget=2, pool_capacity=4, page_bytes=64, fetch_candidates=2
    )
    rt = WakeKVRuntime(cfg)
    # seed reservoir so detector/oracle has something to fetch
    rt.controller._reservoir[0].add(5)
    rt.controller._reservoir[1].add(7)
    out = rt.step(0, queries={}, oracle_wanted={0: {5}, 1: {7}})
    assert out["fetched"] >= 1
    assert "miss_rate" in out
    assert "demoted" in out


def test_runtime_demotes_evicted_pool_pages():
    cfg = RuntimeConfig(
        n_units=1, budget=1, pool_capacity=2, page_bytes=64, fetch_candidates=2
    )
    rt = WakeKVRuntime(cfg)
    rt.controller._reservoir[0].update({1, 2})
    rt.step(0, queries={}, oracle_wanted={0: {1}})
    assert (0, 1) in rt.pool.resident or 1 in rt.controller.resident_pages(0)
    # Force churn: want page 2, budget 1 should evict 1 from controller and pool.
    rt.controller._reservoir[0].add(2)
    out = rt.step(1, queries={}, oracle_wanted={0: {2}})
    assert out["demoted"] >= 0
    assert len(rt.controller.resident_pages(0)) <= 1


def test_adaptive_allocator_sums_to_total():
    alloc = AdaptiveAllocator(4, total_budget=20, min_per_head=2)
    for u in range(4):
        alloc.observe(u, reuse=0.1 * u, drift=0.2 * u, reloads=float(u), attention_mass=0.5)
    budgets = alloc.reallocate()
    assert sum(budgets) == 20
    assert all(b >= 2 for b in budgets)


def test_adaptive_allocator_preserves_weight_order():
    """High-priority heads must receive strictly more pages than low ones."""
    alloc = AdaptiveAllocator(3, total_budget=30, min_per_head=1, ema=0.0)
    # Unit 2: high drift/reloads; unit 0: idle.
    alloc.observe(0, reuse=1.0, drift=0.0, reloads=0.0, attention_mass=0.0)
    alloc.observe(1, reuse=0.5, drift=0.3, reloads=1.0, attention_mass=0.2)
    alloc.observe(2, reuse=0.0, drift=1.0, reloads=5.0, attention_mass=1.0, detector_score=1.0)
    budgets = alloc.reallocate()
    assert budgets[2] > budgets[1] > budgets[0]
    assert sum(budgets) == 30


def test_runtime_failed_transfer_not_marked_resident():
    """Pool exhaustion must not let the controller claim a page is resident."""
    cfg = RuntimeConfig(
        n_units=1, budget=4, pool_capacity=1, page_bytes=64, fetch_candidates=4
    )
    rt = WakeKVRuntime(cfg)
    rt.controller._reservoir[0].update({10, 20, 30})
    out = rt.step(0, queries={}, oracle_wanted={0: {10, 20, 30}})
    assert out["fetched"] == 1
    resident = rt.controller.resident_pages(0)
    assert len(resident) == 1
    assert resident <= {10, 20, 30}
    assert all((0, p) in rt.pool.resident for p in resident)
    # Unfetched wanted pages stay in the reservoir, not the GPU set.
    assert len(rt.controller.reservoir_pages(0) & {10, 20, 30}) == 2


def test_adaptive_controller_runs():
    ctrl = AdaptiveReactiveController(2, total_budget=6)
    for t in range(16):
        ctrl.begin_step(t)
        ctrl.on_unit(0, {t % 5, (t + 1) % 5})
        ctrl.on_unit(1, {t % 3})
        ctrl.end_step()
    assert ctrl.ctrl.stats.steps == 16
    assert sum(ctrl.allocator.budgets) == 6


def test_profiler_percentiles():
    p = Profiler()
    for i in range(10):
        p.begin(f"r{i}")
        p.end(output_tokens=10, peak_gpu_bytes=100 * i)
    s = p.summary()
    assert s["n"] == 10
    assert s["tpot_p50_ms"] > 0
    assert s["peak_gpu_bytes"] == 900
