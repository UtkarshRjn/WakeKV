# Physical (GQA) residency

page_tokens=16 (head_dim/dtype from meta.json when present; CLI fallback head_dim=128 dtype_bytes=2)
trajectories=1

| policy | B | miss | mean pages | peak pages | peak KV bytes | compulsory | reloads |
|---|---:|---:|---:|---:|---:|---:|---:|
| evict | 8 | 0.735209 | 576.0 | 576.0 | 4718592 | 2808 | 268774 |
| evict | 16 | 0.482752 | 1152.0 | 1152.0 | 9437184 | 2808 | 176482 |
| evict | 32 | 0.048368 | 2248.8 | 2304.0 | 18874368 | 2808 | 17682 |
| evict | 64 | 0.000000 | 2421.4 | 2808.0 | 23003136 | 2808 | 0 |
| frozen | 8 | 0.598211 | 994.6 | 1134.0 | 9289728 | 0 | 0 |
| frozen | 16 | 0.418981 | 1388.9 | 1566.0 | 12828672 | 0 | 0 |
| frozen | 32 | 0.109439 | 2145.7 | 2430.0 | 19906560 | 0 | 0 |
| frozen | 64 | 0.084043 | 2240.9 | 2733.0 | 22388736 | 0 | 0 |
| full | - | 0.000000 | 2421.4 | 2808.0 | 23003136 | 0 | 0 |
| reactive | 8 | 0.732121 | 576.0 | 576.0 | 4718592 | 2808 | 267645 |
| reactive | 16 | 0.485744 | 1152.0 | 1152.0 | 9437184 | 2808 | 177576 |
| reactive | 32 | 0.037571 | 2248.8 | 2304.0 | 18874368 | 2808 | 13735 |
| reactive | 64 | 0.000000 | 2421.4 | 2808.0 | 23003136 | 2808 | 0 |

## Matched peak-byte reactive vs frozen

Averaged across trajectories before interpolation (primary): wins=4 ties=0 losses=0 skipped=0

Per-trajectory frontiers then summed (secondary): wins=4 ties=0 losses=0 skipped=0 over 1 trajectories

