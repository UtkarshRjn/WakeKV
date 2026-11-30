# Physical (GQA) residency

page_tokens=16 (head_dim/dtype from meta.json when present; CLI fallback head_dim=128 dtype_bytes=2)
trajectories=9

| policy | B | miss | mean pages | peak pages | peak KV bytes | compulsory | reloads |
|---|---:|---:|---:|---:|---:|---:|---:|
| evict | 8 | 0.892213 | 576.0 | 576.0 | 4718592 | 22687 | 834231 |
| evict | 16 | 0.829148 | 1152.0 | 1152.0 | 9437184 | 22687 | 775754 |
| evict | 32 | 0.754282 | 2304.0 | 2304.0 | 18874368 | 22687 | 705873 |
| evict | 64 | 0.568030 | 4606.0 | 4608.0 | 37748736 | 22687 | 532520 |
| frozen | 8 | 0.570050 | 6025.3 | 6732.6 | 55153095 | 0 | 0 |
| frozen | 16 | 0.476129 | 6432.0 | 7164.6 | 58692039 | 0 | 0 |
| frozen | 32 | 0.366768 | 7240.0 | 8024.7 | 65738069 | 0 | 0 |
| frozen | 64 | 0.256871 | 8747.2 | 9677.2 | 79275804 | 0 | 0 |
| full | - | 0.000000 | 19045.9 | 22687.2 | 185853724 | 0 | 0 |
| reactive | 8 | 0.860606 | 576.0 | 576.0 | 4718592 | 22687 | 804830 |
| reactive | 16 | 0.754795 | 1152.0 | 1152.0 | 9437184 | 22687 | 706730 |
| reactive | 32 | 0.559494 | 2304.0 | 2304.0 | 18874368 | 22687 | 525033 |
| reactive | 64 | 0.294085 | 4606.0 | 4608.0 | 37748736 | 22687 | 276782 |

## Matched peak-byte reactive vs frozen

Averaged across trajectories before interpolation (primary): wins=0 ties=0 losses=0 skipped=4

Per-trajectory frontiers then summed (secondary): wins=0 ties=0 losses=0 skipped=36 over 9 trajectories

