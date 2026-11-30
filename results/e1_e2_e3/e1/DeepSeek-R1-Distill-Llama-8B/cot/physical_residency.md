# Physical (GQA) residency

page_tokens=16 (head_dim/dtype from meta.json when present; CLI fallback head_dim=128 dtype_bytes=2)
trajectories=5

| policy | B | miss | mean pages | peak pages | peak KV bytes | compulsory | reloads |
|---|---:|---:|---:|---:|---:|---:|---:|
| evict | 8 | 0.699150 | 2022.0 | 2048.0 | 16777216 | 22579 | 8422290 |
| evict | 16 | 0.474270 | 3824.8 | 4096.0 | 33554432 | 22579 | 6525922 |
| evict | 32 | 0.210934 | 6592.9 | 8140.8 | 66689434 | 22579 | 3674943 |
| evict | 64 | 0.055538 | 9799.4 | 13772.8 | 112826778 | 22579 | 1128684 |
| frozen | 8 | 0.550863 | 4598.1 | 7180.8 | 58825114 | 0 | 0 |
| frozen | 16 | 0.363981 | 5942.3 | 8716.8 | 71408026 | 0 | 0 |
| frozen | 32 | 0.162051 | 7990.0 | 11744.6 | 96211763 | 0 | 0 |
| frozen | 64 | 0.048955 | 10219.0 | 15737.4 | 128920781 | 0 | 0 |
| full | - | 0.000000 | 12402.8 | 22578.8 | 184965530 | 0 | 0 |
| reactive | 8 | 0.708742 | 2022.0 | 2048.0 | 16777216 | 22579 | 8557582 |
| reactive | 16 | 0.476782 | 3824.8 | 4096.0 | 33554432 | 22579 | 6606425 |
| reactive | 32 | 0.192235 | 6592.9 | 8140.8 | 66689434 | 22579 | 3420907 |
| reactive | 64 | 0.031332 | 9799.4 | 13772.8 | 112826778 | 22579 | 643768 |

## Matched peak-byte reactive vs frozen

Averaged across trajectories before interpolation (primary): wins=3 ties=0 losses=0 skipped=1

Per-trajectory frontiers then summed (secondary): wins=17 ties=0 losses=0 skipped=3 over 5 trajectories

