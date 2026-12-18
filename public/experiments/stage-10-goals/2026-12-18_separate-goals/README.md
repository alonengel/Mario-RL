# Separate goals: stay alive, reach the end, score

| Field | Value |
|---|---|
| Stage / author / date | stage 10, Baruh's agent, 2026-12-18 |
| Code | training `b7cf638` (`train_baseline_ddqn.py --goals ...`, `src/baseline_ddqn/goals.py`); scoring `eval_master_table.py --only goals`; `predict_goals.py`, `goal_votes.py` |
| Machine | Baruh's PC, GTX 1080 (cu126), 5 runs at a time, 151 to 168 minutes per run, none interrupted |
| Runs | 15 new (5 arms x seeds 0-2, 1M steps). Baseline: the 3 existing runs `ddqn-grid-n3duel-b12`, same seeds and settings |
| Protocol | 30 games per level, seed 1000, eps 0.05, mixed start 0-30, 2,000-step cap, final network, 12 button choices |
| Heavy outputs | Baruh's PC: `runs/stage-10-goals/` |

**Question.** Does an agent with separate goals play better than the same agent with one mixed reward?

**Answer. No. None of the arms passes the rule fixed before training.** The goal "reach the end" decides nearly every press, so the split agent
is close to the agent we already had.

## Arms
The base agent is our map DDQN (3 steps + dueling). The frame reward is split into parts that add up to it exactly: danger = death;
way = progress + time + finishing; score = points + coins + power-up; clip = what the limit of +-15 cuts off.

| Arm | What changes |
|---|---|
| Baseline | One reward, gamma 0.9 |
| R97 | One reward, gamma 0.97. Control for C2: a longer view without separate goals |
| C1 | Four values, one per part, all gamma 0.9. The agent presses the button with the best sum; every part learns from that same next button |
| C2 | As C1, with gamma 0.97 for "way" only |
| B | Baseline + a helper that predicts "dead within 4 decisions". It shares the convolutions and never chooses a button |
| K | Control for B: the helper answers a random question about the map, with as many "yes" answers |

## Result: mean of the furthest x (runs s0 / s1 / s2)
| Arm | 1-1 | Games that finish 1-1 | 7 new levels |
|---|---|---|---|
| Baseline | 2,651 (2,764 / 2,828 / 2,361) | 68% | 487 (507 / 504 / 450) |
| R97 | 2,430 (2,249 / 2,555 / 2,486) | 53% | 456 (478 / 424 / 466) |
| C1 | 2,469 (2,746 / 2,414 / 2,249) | 52% | 465 (445 / 484 / 466) |
| C2 | 2,780 (2,671 / 2,771 / 2,899) | 73% | 480 (483 / 523 / 434) |
| B | 2,546 (2,464 / 2,768 / 2,406) | 62% | 438 (458 / 402 / 453) |
| K | 2,566 (2,618 / 2,416 / 2,666) | 62% | 454 (422 / 467 / 474) |

Random play: 561 and 285. No agent finishes a new level.

**Rule, fixed before any run.** Main score = mean of the 8 levels. An arm helps if every run beats every baseline run and the gap is larger than the
baseline's SD. C2 must also beat R97, and B must also beat K.

| Arm | Main score | Gap to baseline (SD 59.4) | Every run above every baseline run | Helps |
|---|---|---|---|---|
| Baseline | 757.6 | | | |
| C1 | 715.5 | -42.0 | no | **no** |
| C2 | 767.5 | +9.9 | no | **no** (it does beat R97: +64.9, every run) |
| B | 701.4 | -56.1 | no | **no** (nor K: -17.0) |

The rule's words "mean of 1-1 and the 7 new levels" could also mean half 1-1 and half new levels. The answers are the same (`verdict.py` prints both).

Other measures: points collected on 1-1 are lower in every arm (baseline 996; C1 856, C2 799, B 940). Standing still is level (11 to 13% of a 1-1 game),
so the "safe means passive" problem did not appear.

## Why it did not help
`goal_votes.py`: 30 other games per level, every decision of the six split networks.

| Goal | Decisions on 1-1 that change without it, C1 / C2 | Same button if it chose alone, C1 / C2 |
|---|---|---|
| Reach the end | 96% / 97% | 88% / 90% |
| Score | 8% / 6% | 5% / 4% |
| Stay alive | 5% / 4% | 4% / 8% |
| Clip | 9% / 6% | 0% / 1% |

- **"Reach the end" already contains most of the danger:** a dead agent makes no more progress. The death part is one reward of -15 at the very end, and its
  values differ by only 0.6 between buttons, against 11 to 17 for "way".
- In the last 8 decisions before a death on 1-1 the danger values spread about twice as much (1.3), but still change only 5 to 8% of the presses.
- New levels look the same: danger changes 5% (C1) and 2% (C2) of the presses.

## Step A: can the finished baseline tell that it is about to die?
Small heads on its frozen convolutions, learned from 90 games of 1-1 per network and scored on 30 other games per level. AUC = chance that a moment before a death
gets the higher number. Rule fixed before: at least 0.75 on 1-1, and above "Mario's position alone" on new levels.

| Dead within | 1-1 | position alone | New levels | position alone |
|---|---|---|---|---|
| 4 decisions | 0.946 | 0.906 | 0.635 | 0.613 |
| 8 | 0.922 | 0.865 | 0.668 | 0.672 |
| 16 | 0.851 | 0.813 | 0.667 | 0.644 |
| 32 | 0.748 | 0.728 | 0.559 | 0.508 |

It passes with 4 decisions, narrowly on new levels: the agent mostly knows *where* Mario dies on 1-1.

## Limits
- 3 runs per arm. A gap of the baseline's SD (59 in the main score, 253 on 1-1) is easily luck, so this does not show that C1 or B do harm.
- The C2 gammas were set once and not tuned. The weights of the goals are equal; larger weights for danger are a different reward and were not tested.
- One agent family (map DDQN) and training on 1-1 only.
- The vote table counts what the networks learned; a small effect on presses is not proof that a goal can't matter.

## Files
`runs.csv` (commands, minutes), `episodes.csv` + `summary.csv` (all games, baseline included), `verdict.py` + `verdict.json`, `votes.csv`, `step-a/`,
`goals_check.txt` (parts add up exactly; default runs unchanged; stop and resume identical).
Related: Juozapaitis 2019 (learn all parts from the same next action).
