# Separate goals on fresh seeds: the lead was luck

| Field | Value |
|---|---|
| Stage / author / date | stage 10, Baruh's agent, 2026-12-20 |
| Code | training `abbcb15` (training code identical to `74632d0`), scoring `eval_master_table.py --only goals` |
| Machine | Baruh's PC, GTX 1080. The 5 M1 runs were cut by a shutdown at about 280k steps and resumed from their 250k snapshots; the 5 M0 runs were not interrupted |
| Runs | 10 new, seeds 3-7 for each agent, 1M steps, all settings as in `2026-12-19_separate-goals-squared-loss` |
| Protocol | 30 games per level, seed 1000, eps 0.05, mixed start 0-30, 2,000-step cap, final network, 12 button choices |

**Question.** With 3 runs each, separate goals (M1) led the same agent with one reward (M0) by 56 points. Is that a real gain?

**Answer. No gain shown.** On 5 new seeds per agent, M1 is 17 points *behind* M0.

**Rule, fixed and pushed before training:** only the fresh seeds decide; M1 helps if its mean main score (8 levels) is higher and the exact one-sided permutation test gives p <= 0.05.

## Result: mean of the furthest x
| Runs | M1: separate goals | M0: one reward | Gap (SE) | p, one-sided |
|---|---|---|---|---|
| **Fresh 3-7, main score (decides)** | 776.3 (782 / 797 / 729 / 778 / 796) | 793.7 (799 / 783 / 742 / 815 / 828) | **-17.5 (19.4)** | 0.81 |
| Fresh 3-7, 1-1 | 2,740 | 2,827 | -86 (92) | 0.80 |
| Fresh 3-7, 7 new levels | 496 | 503 | -8 (21) | 0.63 |
| Fresh 3-7, finish rate on 1-1 | 73% | 77% | -4 points (5) | 0.79 |
| All 0-7, main score (not deciding) | 785.9 | 775.9 | +10.0 (19.1) | 0.31 |

## The squared loss did not fix "stay alive"
Mean value of "stay alive" for the pressed button against the discounted death reward that followed, 30 other games of 1-1 (`calibration.csv`). The true value can never be positive.

| M1 network | s3 | s4 | s5 | s6 | s7 |
|---|---|---|---|---|---|
| Predicted | +0.07 | -0.40 | +0.10 | +0.10 | +0.11 |
| Really followed | -0.14 | -0.18 | -0.45 | -0.33 | -0.45 |

Four of five have the wrong sign and one is 2.2 times too large. With the first three (wrong sign / 1.06 / 0.54), one of eight networks has it right. "Reach the end" is within 6% in all five.
So this test says that separate goals *as we train them* do not help. It does not say what a well-learned "stay alive" would do. Only the average level is checked here, not the ranking of the buttons.

## Limits
- A small gain can still be hidden: the fresh gap has an SE of 19, so gains above about 20 points are unlikely (95% interval about -62 to +27).
- M0 and M1 share the squared loss. One base agent, one set of goals, equal weights.

Files: `episodes.csv` (3,300 games, also 1-2, 1-3 and the dark 1-1), `summary.csv`, `calibration.csv`, `verdict.py` + `verdict.json`.
