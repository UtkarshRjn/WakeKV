# E1 / E2 / E3 measurement artifacts

Camera-ready experiment pass (2026-11-29 … 2026-11-30). Large `log.npz` /
`query.npy` traces stay under local `runs/` (gitignored); derived tables are
committed here. Paper attention logs: `attention-logs-v1` release.

## E1 — GQA-aware physical residency (CPU)

Budgets `8 16 32 64`; policies full / frozen / reactive (reversible LRU) /
evict (destructive LRU). Head dim / dtype from HF configs into older metas
(`head_dim=128`, `bfloat16`).

| Workload | Artifact |
|---|---|
| Qwen2.5-3B NIAH | `e1/Qwen2.5-3B-Instruct/niah/physical_residency.md` |
| Qwen2.5-3B multi-turn | `e1/Qwen2.5-3B-Instruct/multiturn/physical_residency.md` |
| R1-Distill-Qwen-1.5B CoT | `e1/DeepSeek-R1-Distill-Qwen-1.5B/cot/physical_residency.md` |
| R1-Distill-Llama-8B CoT | `e1/DeepSeek-R1-Distill-Llama-8B/cot/physical_residency.md` |

## E2 — Quest-style demand detectors (GPU)

Mistral-7B-Instruct-v0.2, NIAH, context 8192, `max_new_tokens=64`,
`--record-detector-inputs`, `WAKEKV_VERIFY_QUEST=1`,
`WAKEKV_VERIFY_QUEST_ATOL=0.03`.

**Full matrix** (`depths 0.25/0.5/0.75 × seeds 0/1` = 6 trajectories),
finished 2026-11-30 on Nautilus A100-80GB:

- `e2/Mistral-7B-Instruct-v0.2/niah/detectors_budget{8,16,32}.{md,json}`
- `e2/e2_full.log` — run log
- Local traces (not in git): `runs/e2_full_rerun/niah/` (~674 MB)

Full-matrix C=16 page recall (higher is better): oracle **0.905** ›
previous_page_max **0.642** › key_centroid **0.478** › quest **0.438** ›
previous_demand **0.423** › random **0.086**.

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
