#!/usr/bin/env python
"""Offline bakeoff of demand detectors on logged page stats.

This is a controlled offline detector study: a shared causal GPU set evolves
from previous-step oracle demand under a fixed budget. It is not an
end-to-end causal policy evaluation.

CPU candidates are all pages in the current context (``ctx_len``), minus the
GPU set — not the max attended index.

Quest / centroid need ``query.npy`` plus compact extrema
(``kmin_done.npz``, ``kmax_done.npz``, ``kmin_open.npy``, ``kmax_open.npy``,
``open_page.npy``) from instrumentation with ``--record-detector-inputs``.

Legacy final-only ``kmin.npz`` ``[P,D]`` and dense per-step ``[S,P,D]`` layouts
are rejected (future leakage / unbounded host memory).

Camera-ready: run Quest on a small set of short trajectories with
``--record-detector-inputs``; use ``--no-record-detector-inputs`` for long CoT.

  python scripts/attention/analyze_detectors.py runs/<model>/<task> --budget 16
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from wakekv.demand_detector import (
    detect_centroid,
    detect_oracle,
    detect_previous_demand,
    detect_previous_page_max,
    detect_quest,
    detect_random,
    score_selection,
)
from wakekv.instrument import load_compact_key_extrema, lookup_page_extrema


def _wanted_pages(idx_row: np.ndarray, page_size: int) -> set[int]:
    valid = idx_row[idx_row >= 0]
    return set((valid // page_size).tolist()) if valid.size else set()


def _causal_admit(gpu: set[int], prev_wanted: set[int], budget: int) -> set[int]:
    """Admit previous-step demand into the GPU set under ``budget`` (LRU-ish).

    Preference order: pages in ``prev_wanted`` first, then keep existing GPU
    pages, truncated to ``budget``. Independent of the current oracle demand.
    """
    if budget <= 0:
        return set()
    kept: list[int] = []
    for p in prev_wanted:
        if p not in kept:
            kept.append(p)
        if len(kept) >= budget:
            return set(kept)
    for p in gpu:
        if p not in kept:
            kept.append(p)
        if len(kept) >= budget:
            break
    return set(kept[:budget])


def evaluate_run(run_dir: Path, budget: int, page_size: int, seed: int = 0) -> dict:
    data = np.load(run_dir / "log.npz")
    topk_idx = data["topk_idx"]  # [S,L,H,K]
    if "ctx_len" not in data.files:
        raise ValueError(f"{run_dir}/log.npz missing ctx_len; re-log with current instrumentation")
    ctx_len = np.asarray(data["ctx_len"])  # load once
    page_max = np.asarray(data["page_max"]) if "page_max" in data.files else None
    steps, layers, heads, _ = topk_idx.shape
    rng = np.random.default_rng(seed)
    totals = {
        name: {"page_recall": [], "page_precision": [], "latency_s": [], "summary_bytes": []}
        for name in (
            "random", "previous_demand", "previous_page_max",
            "key_centroid", "quest", "oracle_top64",
        )
    }

    meta_path = run_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    n_kv = int(meta.get("n_kv_heads", heads))
    if heads % n_kv != 0:
        raise ValueError(f"n_q_heads={heads} not divisible by n_kv_heads={n_kv}")
    group = heads // n_kv

    has_query = (run_dir / "query.npy").exists()
    compact = load_compact_key_extrema(run_dir) if has_query else {}
    has_quest = bool(has_query and compact)
    if has_query and not compact:
        # Fail loudly on legacy layouts that either leak futures or blow memory.
        if (run_dir / "kmin.npz").exists():
            raise ValueError(
                f"{run_dir} has legacy kmin.npz; re-log with completed_plus_open "
                "extrema (kmin_done.npz + kmin_open.npy). Dense [S,P,D] and "
                "final-only [P,D] layouts are not supported."
            )
    query = np.load(run_dir / "query.npy") if has_quest else None  # [S,L,H,D]

    # Causal GPU residency: evolve with previous-step demand (LRU admit under
    # ``budget``). Never seed the resident set from the current oracle wanted.
    # Shared residency + oracle-driven admits ⇒ offline detector study, not E2E.
    prev_wanted = [[set() for _ in range(heads)] for _ in range(layers)]
    gpu_resident = [[set() for _ in range(heads)] for _ in range(layers)]
    for t in range(steps):
        n_pages = max(1, (int(ctx_len[t]) + page_size - 1) // page_size)
        all_pages = set(range(n_pages))
        for layer in range(layers):
            for head in range(heads):
                wanted = _wanted_pages(topk_idx[t, layer, head], page_size)
                gpu = gpu_resident[layer][head]
                cpu = all_pages - gpu
                if not cpu:
                    prev_wanted[layer][head] = wanted
                    continue
                results = [
                    detect_random(cpu, budget, rng),
                    detect_previous_demand(prev_wanted[layer][head], cpu, budget),
                    detect_oracle(wanted, cpu, budget),
                ]
                if page_max is not None and t > 0:
                    results.append(
                        detect_previous_page_max(page_max[t - 1, layer, head], cpu, budget)
                    )
                if has_quest and query is not None and t < query.shape[0]:
                    q = query[t, layer, head]
                    kv = head // group
                    kmin: dict[int, np.ndarray] = {}
                    kmax: dict[int, np.ndarray] = {}
                    for p in cpu:
                        pair = lookup_page_extrema(compact, t, layer, kv, p)
                        if pair is None:
                            continue
                        kmin[p], kmax[p] = pair
                    if kmin:
                        cents = {p: 0.5 * (kmin[p] + kmax[p]) for p in kmin}
                        results.append(detect_quest(q, kmin, kmax, cpu, budget))
                        results.append(detect_centroid(q, cents, cpu, budget))
                for det in results:
                    metrics = score_selection(det.selected, wanted & cpu)
                    bucket = totals[det.name]
                    bucket["page_recall"].append(metrics["page_recall"])
                    bucket["page_precision"].append(metrics["page_precision"])
                    bucket["latency_s"].append(det.latency_s)
                    bucket["summary_bytes"].append(det.summary_bytes)
                # After scoring, admit this step's demand for t+1 (never used above).
                gpu_resident[layer][head] = _causal_admit(gpu, wanted, budget)
                prev_wanted[layer][head] = wanted

    summary = {}
    for name, bucket in totals.items():
        if not bucket["page_recall"]:
            continue
        summary[name] = {
            "page_recall": float(np.mean(bucket["page_recall"])),
            "page_precision": float(np.mean(bucket["page_precision"])),
            "mean_latency_s": float(np.mean(bucket["latency_s"])),
            "mean_summary_bytes": float(np.mean(bucket["summary_bytes"])),
            "n": len(bucket["page_recall"]),
        }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task_dir")
    ap.add_argument("--budget", type=int, default=16)
    ap.add_argument("--page-size", type=int, default=16)
    args = ap.parse_args()
    task_dir = Path(args.task_dir)
    run_dirs = sorted(d for d in task_dir.iterdir() if (d / "log.npz").exists())
    if not run_dirs:
        sys.exit(f"no runs under {task_dir}")
    all_sum = []
    for rd in run_dirs:
        all_sum.append(evaluate_run(rd, args.budget, args.page_size))
    # average across runs
    keys = sorted({k for s in all_sum for k in s})
    lines = [f"# Detector bakeoff (C={args.budget})", "",
             "| detector | page recall | precision | latency s | summary bytes |",
             "|---|---:|---:|---:|---:|"]
    merged = {}
    for k in keys:
        vals = [s[k] for s in all_sum if k in s]
        merged[k] = {
            "page_recall": float(np.mean([v["page_recall"] for v in vals])),
            "page_precision": float(np.mean([v["page_precision"] for v in vals])),
            "mean_latency_s": float(np.mean([v["mean_latency_s"] for v in vals])),
            "mean_summary_bytes": float(np.mean([v["mean_summary_bytes"] for v in vals])),
        }
        lines.append(
            f"| {k} | {merged[k]['page_recall']:.3f} | {merged[k]['page_precision']:.3f} | "
            f"{merged[k]['mean_latency_s']:.2e} | {merged[k]['mean_summary_bytes']:.0f} |"
        )
    out_md = task_dir / "detectors.md"
    out_md.write_text("\n".join(lines) + "\n")
    out_json = task_dir / "detectors.json"
    out_json.write_text(json.dumps(merged, indent=2) + "\n")
    print(f"wrote {out_md}")


if __name__ == "__main__":
    main()
