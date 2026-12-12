# B5: compress the screen into states, then solve the table

**Status:** arm A finished, arms B-D running. Sections "Plan" and "Final scoring" were written 2026-12-11 17:50,
before any arm B-D result. Arm A's practice results below were already known.

## Plan
Level 1-1, 2 actions, 1M steps, 3 seeds. A front-end turns the picture into a state number; a table of
"state + action -> next state" is built from play and used by four algorithms.

| Front-end | Size chosen in the 100k pilots | Arms |
|---|---|---|
| Downscale 12x16, 8 grey levels | `downscale:12,16,8` | A-D, plus A at gamma 0.99 |
| FSQ (our encoder-decoder) | `fsq_f16` | A-D |
| DINOv2 (open model) | `dino_k12` | A only |

| Arm | Algorithm | Settings |
|---|---|---|
| A | Value iteration | gamma 0.9, epsilon 1.0 -> 0.05 over 100k steps |
| B | MBIE-EB optimism | beta 5, re-solved every 5k steps |
| C | Prioritized sweeping | 10 backups per step |
| D | Q-learning | epsilon = 100 / (100 + episodes) |

- **Front-ends for B-D:** the best 2 by arm A's practice score (mean of the last 3 evaluations, seed 2000).
- **Dropped from the approved plan:** beta 1 for arm B. Only beta 5 runs.
- **What "optimal" means:** the best policy for the table we built, not for Mario.

## Arm A, practice score (seed 2000, not the final score)
| Front-end | Seeds 0, 1, 2 | Mean (SD) |
|---|---|---|
| Downscale | 846, 867, 914 | 876 (35) |
| FSQ | 870, 637, 818 | 775 (122) |
| DINOv2 | 795, 674, 566 | 678 (115) |
| Random play | | 845 |

No run reached the flag in any evaluation.

## Final scoring
Every seed of every row, final network, once: 30 episodes, seed 1000, epsilon 0.05, mixed starts 0-30, 2,000-step cap.
Levels: 1-1, 1-1 dark sky, 1-2, 1-3, and the 7 test levels. The minimum success criterion is beating random on 1-1.

## Results (added 2026-12-12, after all 30 runs finished)
Scored with `public/project/scripts/eval_embed_tabular.py`. Before scoring, `--check` replayed each run's last
training evaluation (seed 2000, 10 episodes) from its saved table: 30 of 30 matched `eval.csv`. Final scoring:
330 jobs (30 runs x 11 cells), 0 failures, 0 flags. Files: `scores/summary.csv` (one row per run),
`scores/jobs/` (one CSV per run and cell), `scores/check/`.

Mean over 3 seeds. 1-1 column also gives each seed. Test 7 = mean over 2-1, 3-3, 4-2, 5-1, 6-2, 6-4, 7-1 of
max_x / random max_x (right2 buttons), so random = 1.00. Unseen = share of 1-1 steps whose state the table never saw.

| Arm | Front-end | 1-1 (seeds 0, 1, 2) | SD | Dark sky | 1-2 | 1-3 | Test 7 | Unseen | Training (3 runs) |
|---|---|---|---|---|---|---|---|---|---|
| A value iteration | Downscale | 896 (912, 884, 892) | 14 | 474 | 391 | 306 | 0.88 | 0.19 | 5.1 h CPU |
| A value iteration | FSQ | 724 (751, 656, 765) | 59 | 525 | 403 | 312 | 0.96 | 0.04 | 4.9 h CPU |
| A value iteration | DINOv2 | 738 (744, 754, 716) | 19 | 582 | 367 | 348 | 0.94 | 0.01 | 20.2 h CPU + GTX 1080 |
| B MBIE-EB | Downscale | 834 (896, 716, 890) | 102 | 474 | 391 | 294 | 0.83 | 0.48 | 4.9 h CPU |
| B MBIE-EB | FSQ | 891 (927, 790, 955) | 89 | 502 | 416 | 354 | 0.88 | 0.04 | 5.4 h CPU |
| C prioritized sweeping | Downscale | 788 (733, 766, 865) | 69 | 474 | 391 | 343 | 0.87 | 0.33 | 5.6 h CPU |
| C prioritized sweeping | FSQ | 844 (823, 1006, 704) | 152 | 514 | 292 | 321 | 0.92 | 0.03 | 7.0 h CPU |
| D Q-learning | Downscale | 887 (857, 1039, 766) | 139 | 474 | 391 | 294 | 0.86 | 0.40 | 5.0 h CPU |
| D Q-learning | FSQ | 798 (811, 747, 834) | 45 | 454 | 221 | 352 | 0.88 | 0.03 | 5.4 h CPU |
| A, gamma 0.99 | Downscale | 812 (961, 800, 676) | 143 | 474 | 391 | 371 | 0.85 | 0.29 | 4.3 h CPU |
| Random play | | 845 | | 845 | 648 | 333 | 1.00 | | |

Training time = wall-clock of training plus its evaluations, summed over the 3 runs.

**Findings**
- **Minimum criterion (beat random on 1-1):** only A + downscale has every seed above random (884-912 vs 845),
  by about 6% on the mean. No other row has all three seeds above random.
- **Algorithms:** B, C and D are within seed noise of A and of each other. Gamma 0.99 did not help (812 vs 896).
- **DINOv2:** four times the training time, no better on 1-1. Fewest unseen states (1%), but that did not give better play.
- **Transfer:** every row is below random on the dark sky and on 1-2, and below 1.00 on the 7 test levels. 1-3 is near random.
- **Why downscale gives identical numbers off 1-1:** on a new look almost every downscaled state is unseen, so the
  policy falls back to the same default for all seeds (dark sky 474.5 and 1-2 390.6 in all 15 downscale runs).
- **Flags:** Q-learning reached the flag in training (up to 35 times in a run), never in the final scoring.
- **Compared with B4** (cells from game memory, same idea): B4 reaches 2,606 on 1-1. Cells cut from the picture lose
  what the plan needs; the Bellman solution is optimal for the abstract table, not for Mario.
