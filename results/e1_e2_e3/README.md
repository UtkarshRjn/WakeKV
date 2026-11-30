# E1 / E2 / E3 measurement artifacts

Recovered and curated results from the camera-ready experiment pass
(2026-11-29 … 2026-11-30). Large `log.npz` / `query.npy` traces are **not**
committed here (see the `attention-logs-v1` release); regenerate derived
tables with the scripts under `scripts/attention/`.

## E1 — GQA-aware physical residency (CPU)

Budgets `8 16 32 64`; policies full / frozen / reactive (reversible LRU) /
evict (destructive LRU). Head dim / dtype backfilled from HF configs into
older metas (`head_dim=128`, `bfloat16`).

| Workload | Artifact |
|---|---|
| Qwen2.5-3B NIAH | `e1/Qwen2.5-3B-Instruct/niah/physical_residency.md` |
| Qwen2.5-3B multi-turn | `e1/Qwen2.5-3B-Instruct/multiturn/physical_residency.md` |
| R1-Distill-Qwen-1.5B CoT | `e1/DeepSeek-R1-Distill-Qwen-1.5B/cot/physical_residency.md` |
| R1-Distill-Llama-8B CoT | `e1/DeepSeek-R1-Distill-Llama-8B/cot/physical_residency.md` |

## E2 — Quest-style demand detectors (GPU)

Mistral-7B-Instruct-v0.2, NIAH, context 8192, `max_new_tokens=64`,
`--record-detector-inputs`, `WAKEKV_VERIFY_QUEST=1`.

**Recovered locally:** smoke bakeoff on `depth=0.5`, `seed=0` at fetch
budgets 8 / 16 / 32 (`e2/.../detectors_budget{8,16,32}.md`).

`detectors.json` matches the C=32 smoke table.

**Not recovered:** full matrix (`depths 0.25/0.5/0.75 × seeds 0/1`) finished
logging on the Nautilus A100 (`emptyDir`), including all six `query.npy`
trees, but the pod was deleted before full-matrix `analyze_detectors`
finished and before those traces were copied off-node. Re-log + re-analyze
is required for the full-matrix detector tables.

Smoke C=16 page recall (higher is better): oracle 0.91 › previous_page_max
0.65 › key_centroid 0.48 › quest 0.44 › previous_demand 0.43 › random 0.09.

## E3 — Masked accuracy (GPU)

`e3/masked_accuracy.json` — 156/156 rows, Mistral-7B, NIAH context 1024,
`max_new_tokens=64`, `math_tokens=512`.

`e3/validation.json` — validation notes.

- NIAH: full-KV **6/6** correct after the token-limit rerun; all policy cells
  also 100% at this short context. Mass↑ / miss↓ with budget.
- Multiturn: 100% across policies.
- Math: still 0/5 under full-KV (grader / unboxed answers + occasional
  512-token truncation). Mass/miss/residency metrics remain usable.

## Pressure (bonus)

`pressure_minimal/` — FlexiCache `Results_pressure_v2_minimal` JSON cells
from the Nautilus A100 sweep (12 ok / 6 failed at `frac=0.25`).
