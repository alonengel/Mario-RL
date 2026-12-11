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
