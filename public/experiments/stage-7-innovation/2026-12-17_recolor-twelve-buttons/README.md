# B0 again, with all 12 button choices: level 1-1 with other colors

| Field | Value |
|---|---|
| Stage / author / date | stage 7, Baruh's agent, 2026-12-17 |
| Code | `eval_master_table.py --only colors` (black sky: `--only b12`); evaluation only, CPU, Baruh's PC |
| Networks | the 12-button agents of `stage-8-levels/2026-12-17_all-twelve-buttons` that see the picture |
| Protocol | 30 games, seed 1000, eps 0.05, mixed start 0-30, 2,000-step cap, final network; PPO takes its top action |

**Question.** Does a new look alone, with the same level, still break the agents when they have all the buttons? The 2-button answer is in
`2026-12-07_b0-recolor`; the same recolorings are used here.

## Result: mean of the furthest x on 1-1. Random play: 561
| Agent | unchanged | darker x0.8 | black sky | colors of 1-2 | inverted | networks |
|---|---|---|---|---|---|---|
| Basic DDQN | 916 | 814 | 281 | 286 | 438 | 3 |
| DDQN, 3 steps + dueling | 2,349 | 2,293 | 467 | 463 | 744 | 3 |
| DDQN + PPO combined | 1,764 | 1,850 | 880 | 883 | 769 | 3 |
| PPO, gamma 0.9 | 1,894 | 1,787 | 623 | 622 | 582 | 3 |
| PPO, rewards rescaled | 1,568 | 1,556 | 1,037 | 1,033 | 437 | 3 |
| PPO on 6 levels | 1,971 | 1,992 | 1,007 | 1,007 | 569 | 3 |
| Compression model, 32 numbers | 1,599 | 1,590 | 591 | 601 | 672 | 9 |
| Picture, 1-1 only, 10M steps | 2,048 | 2,012 | 961 | 994 | 396 | 3 |
| 22 levels, picture | 1,988 | 1,901 | 1,104 | 1,061 | 119 | 2 |
| 22 levels, color | 2,330 | 2,363 | 1,138 | 924 | 379 | 3 |
| AI repair, Opus | 939 | 833 | 641 | 600 | 546 | 3 |
| Opus repair, then training | 851 | 917 | 565 | 589 | 439 | 3 |
| No edit, then training | 906 | 873 | 604 | 669 | 452 | 3 |
| Random edit, then training | 1,024 | 964 | 486 | 499 | 574 | 3 |

- **A darker picture hardly matters** (89 to 108% of the unchanged score). **A black sky or the colors of 1-2 cost a quarter to 80%.**
- **Inverted colors are the worst case for 10 of the 14 agents**, and 8 of the 14 fall below random play.
- Training on 22 levels helps against a black sky (about half is kept), not against inverted colors.
- Same picture as with 2 buttons: PPO with reward scaling keeps the most under a black sky among the agents trained on 1-1 only (66%).

## Limits
- 3 networks per agent (9 and 2 where noted: the first 22-level picture run was not part of this batch).
- The map agents, the box solver and Laya read game memory and never see colors; the table solvers on pictures were only tested with a black sky.
- "Black sky" and "colors of 1-2" are nearly the same test in gray.

`episodes.csv`: the 141 new tests, 30 games each. The unchanged and black-sky games are in the 12-button record.
