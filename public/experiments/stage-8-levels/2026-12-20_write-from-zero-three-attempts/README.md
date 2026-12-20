# Write from zero, 2 buttons: all three attempts on every level

| Field | Value |
|---|---|
| Stage / date | stage 8, 2026-12-20. Adds attempts `z2` and `z3` (J3z2, Alon's PC, 2026-12-18) to `2026-12-14_write-from-zero-scores` |
| Networks | final networks from the Drive; SHA-256 equal to `SHA256SUMS.txt` and to each attempt's own final summary |
| Scored by | Baruh's PC, `eval_master_table.py --only wsp_zero`, no AI |
| Protocol | 30 games per level, seed 1000, eps 0.05, mixed start 0-30, 2,000-step cap, 2 button choices |
| Check | 1-1 replays Alon's recorded games one by one for all three (`repro.csv`) |

## Results: mean of the furthest x
| Network | 1-1 | Finish 1-1 | 1-2 | 1-3 | 7 test levels, distance | x random |
|---|---|---|---|---|---|---|
| `z1` | 2,908 | 24 / 30 | 808 | 566 | 849 | 2.10 |
| `z2` | 2,470 | 17 / 30 | 794 | 447 | 748 | 1.78 |
| `z3` | 2,916 | 24 / 30 | 866 | 693 | 752 | 1.85 |
| **Mean of the three (SD)** | **2,765 (255)** | 22 / 30 | 822 | 568 | **783** | **1.91 (0.17)** |
| Our three rules (Hazard) | 1,891 | 5 / 30 | 865 | 631 | 713 | 1.69 |
| Random play | 845 | | 648 | 333 | 407 | 1.00 |

| Test level | 2-1 | 3-3 | 4-2 | 5-1 | 6-2 | 6-4 | 7-1 |
|---|---|---|---|---|---|---|---|
| `z1` | 904 | 890 | 282 | 1,398 | 882 | 524 | 1,061 |
| `z2` | 390 | 440 | 280 | 1,856 | 789 | 250 | 1,233 |
| `z3` | 1,084 | 411 | 836 | 838 | 1,077 | 434 | 584 |
| Hazard | 896 | 459 | 265 | 880 | 1,078 | 442 | 971 |

- **The first attempt was the best of three on new levels,** so the single-network number (2.10) was too high. The mean is 1.91.
- All three are above Hazard on the test-level mean, but `z2` and `z3` by only 35 to 39 points.
- **Single levels are mostly luck of the attempt:** 4-2 is 836 for `z3` and about 280 for the others; 5-1 runs from 838 to 1,856.
- Some games finish a level nobody wrote rules for: 5-1 (`z1` 1 of 30, `z2` 5 of 30) and 7-1 (`z1` 2, `z2` 1).

## Limits
- The model may know the game from its own training, and it was told its rules. It reads a map from game memory.
- Compare distances, not "x random", with agents that have 7 or 12 buttons.
