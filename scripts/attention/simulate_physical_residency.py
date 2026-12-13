#!/usr/bin/env python
"""GQA-aware physical-byte residency sweep over logged attention.

  python scripts/attention/simulate_physical_residency.py runs/<model>/<task> \\
      [--budgets 8 16 32 64] [--page-size 16] [--head-dim 128]

Reads n_kv_heads from meta.json when present; otherwise assumes MHA
(n_kv_heads == n_q_heads). Writes physical_residency.md into the task dir.

Matched-memory comparisons average each (policy, budget) across trajectories
before interpolation, and also report per-trajectory win totals.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from wakekv.physical_residency import (
    average_physical_stats,
    matched_memory_wins,
    matched_memory_wins_per_trajectory,
    simulate_physical,
)
from wakekv.residency import wanted_stream_from_log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task_dir")
    ap.add_argument("--budgets", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--dtype-bytes", type=int, default=2)
    ap.add_argument("--unstable-frac", type=float, default=0.25)
    args = ap.parse_args()

    task_dir = Path(args.task_dir)
    run_dirs = sorted(d for d in task_dir.iterdir() if (d / "log.npz").exists())
    if not run_dirs:
        sys.exit(f"no runs under {task_dir}")

    agg: dict[tuple, list] = defaultdict(list)
    per_traj: list[list] = []
    # Prefer per-run meta head_dim / dtype when present; CLI is the fallback.
    head_dim = args.head_dim
    dtype_bytes = args.dtype_bytes
    for rd in run_dirs:
        data = np.load(rd / "log.npz")
        stream, n_units = wanted_stream_from_log(data["topk_idx"], args.page_size)
        n_layers = int(data["topk_idx"].shape[1])
        n_q = int(data["topk_idx"].shape[2])
        meta_path = rd / "meta.json"
        n_kv = n_q
        run_head_dim = head_dim
        run_dtype_bytes = dtype_bytes
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            n_kv = int(meta.get("n_kv_heads", n_q))
            if "head_dim" in meta:
                run_head_dim = int(meta["head_dim"])
            if "dtype_bytes" in meta:
                run_dtype_bytes = int(meta["dtype_bytes"])
            elif meta.get("dtype") in ("float16", "bfloat16", "fp16", "bf16"):
                run_dtype_bytes = 2
            elif meta.get("dtype") in ("float32", "fp32"):
                run_dtype_bytes = 4
        assert n_units == n_layers * n_q
        traj_rows = []
        for policy in ("full", "frozen", "reactive", "evict"):
            budgets = [None] if policy == "full" else args.budgets
            for b in budgets:
                st = simulate_physical(
                    stream,
                    n_layers=n_layers,
                    n_q_heads=n_q,
                    n_kv_heads=n_kv,
                    policy=policy,
                    budget=b,
                    page_tokens=args.page_size,
                    head_dim=run_head_dim,
                    dtype_bytes=run_dtype_bytes,
                    unstable_frac=args.unstable_frac,
                )
                agg[(st.policy, st.budget)].append(st)
                traj_rows.append(st)
        per_traj.append(traj_rows)

    lines = [
        "# Physical (GQA) residency",
        "",
        f"page_tokens={args.page_size} (head_dim/dtype from meta.json when present; "
        f"CLI fallback head_dim={args.head_dim} dtype_bytes={args.dtype_bytes})",
        f"trajectories={len(run_dirs)}",
        "",
        "| policy | B | miss | mean pages | peak pages | peak KV bytes | compulsory | reloads |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    averaged = []
    for (pol, b), sts in sorted(agg.items(), key=lambda x: (x[0][0], x[0][1] or -1)):
        avg = average_physical_stats(sts)
        averaged.append(avg)
        lines.append(
            f"| {pol} | {b if b is not None else '-'} | {avg.miss_rate:.6f} | "
            f"{avg.mean_resident_pages:.1f} | {avg.peak_resident_pages:.1f} | "
            f"{avg.peak_kv_bytes():.0f} | {avg.compulsory_admissions:.0f} | "
            f"{avg.reloads:.0f} |"
        )

    # Aggregate-then-interpolate (primary): one frontier from mean operating points.
    wins_agg = matched_memory_wins(averaged, "frozen", "reactive")
    # Per-trajectory frontiers, then sum outcomes (secondary check).
    wins_traj = matched_memory_wins_per_trajectory(per_traj, "frozen", "reactive")
    lines += [
        "",
        "## Matched peak-byte reactive vs frozen",
        "",
        "Averaged across trajectories before interpolation "
        f"(primary): wins={wins_agg['wins']} ties={wins_agg['ties']} "
        f"losses={wins_agg['losses']} skipped={wins_agg['skipped']}",
        "",
        "Per-trajectory frontiers then summed "
        f"(secondary): wins={wins_traj['wins']} ties={wins_traj['ties']} "
        f"losses={wins_traj['losses']} skipped={wins_traj['skipped']} "
        f"over {wins_traj['n_trajectories']} trajectories",
        "",
    ]
    out = task_dir / "physical_residency.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
