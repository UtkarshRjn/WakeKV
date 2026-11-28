"""Tests for Quest-style and baseline demand detectors."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from wakekv.demand_detector import (
    detect_oracle,
    detect_previous_demand,
    detect_quest,
    detect_random,
    quest_score,
    score_selection,
    update_key_extrema,
)


def _load_analyze_detectors():
    path = Path(__file__).resolve().parents[1] / "scripts/attention/analyze_detectors.py"
    spec = importlib.util.spec_from_file_location("analyze_detectors", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_quest_score_upper_bounds_dot():
    q = np.array([1.0, -1.0])
    kmin = np.array([-2.0, -3.0])
    kmax = np.array([4.0, 5.0])
    # max of q*kmin and q*kmax per dim: max(1*-2, 1*4)=4; max(-1*-3, -1*5)=3
    assert quest_score(q, kmin, kmax) == 7.0


def test_detect_quest_ranks_true_page_high():
    d = 8
    q = np.ones(d)
    kmin, kmax = {}, {}
    # page 0 aligned with q; page 1 anti-aligned
    update_key_extrema(kmin, kmax, 0, np.ones((4, d)))
    update_key_extrema(kmin, kmax, 1, -np.ones((4, d)))
    det = detect_quest(q, kmin, kmax, {0, 1}, budget=1)
    assert det.selected == {0}


def test_score_selection_and_oracle():
    wanted = {1, 2, 3}
    selected = {2, 4}
    m = score_selection(selected, wanted)
    assert m["n_hit"] == 1
    assert abs(m["page_recall"] - 1 / 3) < 1e-9
    ora = detect_oracle(wanted, {1, 2, 3, 9}, budget=2)
    assert len(ora.selected) == 2
    assert ora.selected <= {1, 2, 3, 9}


def test_previous_demand_prefers_overlap():
    det = detect_previous_demand({5, 6}, {5, 6, 7, 8}, budget=2)
    assert 5 in det.selected and 6 in det.selected


def test_random_respects_budget():
    rng = np.random.default_rng(0)
    det = detect_random(set(range(20)), budget=3, rng=rng)
    assert len(det.selected) == 3


def test_causal_admit_ignores_future_demand():
    mod = _load_analyze_detectors()
    gpu = {0, 1}
    # Prefer previous wanted {2, 3}; do not keep stale GPU pages above budget.
    out = mod._causal_admit(gpu, prev_wanted={2, 3}, budget=2)
    assert out == {2, 3}


def test_detector_eval_gpu_not_seeded_from_current_wanted(tmp_path):
    """GPU residency must not be half of the current oracle demand.

    Oracle-seeded GPU would park half of wanted on-device, so the CPU set
    would only contain the other half and oracle recall would be 0.5 even
    with budget covering all demand. Causal start leaves GPU empty.
    """
    mod = _load_analyze_detectors()
    topk = np.full((1, 1, 1, 4), -1, dtype=np.int64)
    topk[0, 0, 0] = np.array([0, 16, 32, 48])  # pages 0,1,2,3 with page_size=16
    run = tmp_path / "r0"
    run.mkdir()
    np.savez(run / "log.npz", topk_idx=topk, ctx_len=np.array([64], dtype=np.int32))
    summary = mod.evaluate_run(run, budget=4, page_size=16, seed=0)
    assert summary["oracle_top64"]["page_recall"] == 1.0
    assert summary["oracle_top64"]["n"] == 1


def test_detector_cpu_range_uses_ctx_len_not_max_attended(tmp_path):
    """CPU universe is ceil(ctx_len/page_size), including unattended tail pages."""
    mod = _load_analyze_detectors()
    # Attend only page 0; context covers pages 0..3 (64 tokens, page_size=16).
    topk = np.full((1, 1, 1, 1), 0, dtype=np.int64)
    run = tmp_path / "r1"
    run.mkdir()
    np.savez(run / "log.npz", topk_idx=topk, ctx_len=np.array([64], dtype=np.int32))
    summary = mod.evaluate_run(run, budget=1, page_size=16, seed=0)
    # Random over a 4-page CPU set is well-defined; oracle recall 1.0 on page 0.
    assert summary["oracle_top64"]["page_recall"] == 1.0
    assert summary["random"]["n"] == 1


def test_detector_rejects_legacy_final_only_extrema(tmp_path):
    """Final-only [P,D] extrema leak future tokens and must not be scored."""
    mod = _load_analyze_detectors()
    topk = np.full((2, 1, 1, 1), 0, dtype=np.int64)
    run = tmp_path / "r2"
    run.mkdir()
    np.savez(run / "log.npz", topk_idx=topk, ctx_len=np.array([16, 32], dtype=np.int32))
    q = np.zeros((2, 1, 1, 4), dtype=np.float16)
    np.save(run / "query.npy", q)
    # Legacy layout: [P, D] instead of [S, P, D]
    np.savez(run / "kmin.npz", **{"l0_h0": np.zeros((2, 4), dtype=np.float32)})
    np.savez(run / "kmax.npz", **{"l0_h0": np.ones((2, 4), dtype=np.float32)})
    with pytest.raises(ValueError, match="per-step"):
        mod.evaluate_run(run, budget=1, page_size=16, seed=0)
