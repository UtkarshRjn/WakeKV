# Physical (GQA) residency

page_tokens=16 (head_dim/dtype from meta.json when present; CLI fallback head_dim=128 dtype_bytes=2)
trajectories=5

| policy | B | miss | mean pages | peak pages | peak KV bytes | compulsory | reloads |
|---|---:|---:|---:|---:|---:|---:|---:|
| evict | 8 | 0.650913 | 439.5 | 448.0 | 3670016 | 3562 | 1098869 |
| evict | 16 | 0.389434 | 816.7 | 896.0 | 7340032 | 3562 | 797708 |
| evict | 32 | 0.129445 | 1337.9 | 1758.4 | 14404813 | 3562 | 402911 |
| evict | 64 | 0.024419 | 1786.6 | 2654.4 | 21744845 | 3562 | 104774 |
| frozen | 8 | 0.522843 | 830.2 | 1226.4 | 10046669 | 0 | 0 |
| frozen | 16 | 0.315839 | 1110.2 | 1562.4 | 12799181 | 0 | 0 |
| frozen | 32 | 0.112957 | 1493.5 | 2200.6 | 18027315 | 0 | 0 |
| frozen | 64 | 0.034779 | 1797.6 | 2810.0 | 23019520 | 0 | 0 |
| full | - | 0.000000 | 2025.7 | 3561.6 | 29176627 | 0 | 0 |
| reactive | 8 | 0.655779 | 439.5 | 448.0 | 3670016 | 3562 | 1109694 |
| reactive | 16 | 0.392064 | 816.7 | 896.0 | 7340032 | 3562 | 808387 |
| reactive | 32 | 0.118386 | 1337.9 | 1758.4 | 14404813 | 3562 | 378225 |
| reactive | 64 | 0.014081 | 1786.6 | 2654.4 | 21744845 | 3562 | 60580 |

## Matched peak-byte reactive vs frozen

Averaged across trajectories before interpolation (primary): wins=3 ties=0 losses=0 skipped=1

Per-trajectory frontiers then summed (secondary): wins=18 ties=0 losses=0 skipped=2 over 5 trajectories

