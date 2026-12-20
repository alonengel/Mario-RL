# The network written from zero (J3z): all levels

| Field | Value |
|---|---|
| Stage / date | stage 8, 2026-12-14. The attempt itself: `../../stage-7-innovation/2026-12-13_write-from-zero/README.md` |
| Networks | `wsp_zero`: the one pilot attempt, checked against `checkpoints/2026-12-14_j3z-write-from-zero/SHA256SUMS.txt` (14/14 OK). `ref_hazard`, `ref_hop`: our two simple hand-written networks |
| Scored by | Baruh's PC, `eval_master_table.py --only wsp_zero,ref_hop,ref_hazard` |
| Protocol | 30 episodes, seed 1000, eps 0.05, mixed start 0-30, 2,000-step cap; scored once |
| Check | 1-1 replays the recorded games episode by episode for all three (`repro.csv`) |

**Added 2026-12-20:** two more attempts are scored. The mean of the three is 2,765 on 1-1 and 783 (1.91 x random) on the test levels: `../2026-12-20_write-from-zero-three-attempts`.

## Results

| Network | 1-1 | 1-1 dark sky | 1-2 | 1-3 | 7 test levels (x random, 2 buttons) |
|---|---|---|---|---|---|
| **Written from zero** (1 network) | **2,908.3** | 2,908.3 | 808.0 | 566.0 | **2.10** |
| Hazard (3 rules) | 1,891.1 | 1,891.1 | 864.5 | 631.5 | 1.69 |
| Hop (1 rule) | 1,038.4 | 1,038.4 | 849.4 | 400.8 | 1.35 |
| Map DDQN trained on 1-1 (3 networks) | 2,264.2 | | | | 1.23 |
| Random play | 845 | 845 | 648 | 333 | 1.00 |

All of these read the object map from game memory, so the dark sky changes nothing.

## Test levels, mean furthest x

| Network | 2-1 | 3-3 | 4-2 | 5-1 | 6-2 | 6-4 | 7-1 | Mean |
|---|---|---|---|---|---|---|---|---|
| Written from zero | 904 | 890 | 282 | 1,398 | 882 | 524 | 1,061 | **849** |
| Hazard | 896 | 459 | 265 | 880 | 1,078 | 442 | 971 | 713 |
| Map PPO trained on 22 levels (3 networks, 7 buttons) | 1,075 | 442 | 397 | 905 | 699 | 388 | 697 | 658 |
| Random, 2 buttons | 491 | 309 | 301 | 434 | 603 | 270 | 441 | 407 |

- **Highest mean distance on the test levels of all agents scored so far,** although it is one network and was written
  for 1-1. The 22-level agents use 7 buttons, so compare distances and not the "x random" values.
- **Not on every level:** clearly above Hazard on 3-3 and 5-1, clearly below it on 6-2, below random on 4-2. On 1-2 and 1-3 it is
  slightly below Hazard.
- **Even the three-rule Hazard is above the average of every trained group on this mean** (one of the three 22-level map
  networks is higher, 729). On new levels, rules about what is right in front of
  Mario carry over better than what our agents learned.

## Extra check: 100 new games on 1-1 (seed 5000)
Not part of the protocol; run once, after the result was known. `extra_seed5000.py`, `extra_seed5000.csv`.

| Network | Mean (SE) | Finished |
|---|---|---|
| Written from zero | 2,809.2 (65.3) | 70 of 100 |
| Trained map DDQN, seeds 0 / 1 / 2 | 2,525.2 / 2,263.2 / 2,569.1 (71-91) | 43 / 43 / 50 |
| Hazard | 1,909.3 (71.6) | 15 of 100 |

## Limits
- One attempt, one network. The random starts measure luck within the games, not between attempts.
- The model may know Super Mario Bros. from its own training, and it was told the rules of the game. The trained agents got neither.
- It reads a map of objects from game memory, not the picture.
