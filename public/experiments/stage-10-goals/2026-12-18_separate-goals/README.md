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

**Answer. No. None of the arms passes the rule fixed before training.** In the split agents the goal "reach the end"
decides nearly every press on 1-1.

## Arms
The base agent is our map DDQN (3 steps + dueling). The frame reward is split into parts that add up to it exactly: danger = death;
way = progress + time + finishing; score = points + coins + power-up; clip = what the limit of +-15 cuts off.

| Arm | What changes |
|---|---|
| Baseline | One reward, gamma 0.9 |
| R97 | One reward, gamma 0.97. Control for C2: a longer view without separate goals |
| C1 | Four values, one per part, all gamma 0.9. The agent presses the button with the best sum; every part learns from that same next button. Four Smooth-L1 losses, one per part, are added up (the baseline has one loss on the whole reward) |
| C2 | As C1, with gamma 0.97 for "way" only |
| B | Baseline + a helper that predicts "dead within 4 decisions". It shares the convolutions and never chooses a button |
| K | Control for B: the helper answers a random question about the map, with as many "yes" answers at the start of training. Later it has about 4 to 9 times more than B, so the match is loose |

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

C2 beats R97 mainly on 1-1 (+350); on the new levels the gap is +24 and not every run is above. R97 itself is 55 below the baseline, so this shows at most that a
longer view for "way" alone hurts less than a longer view for everything. The two also differ in the finishing bonus: in C2 its cut is seen with the shorter view.

Changed on 2026-12-18, before training: R97 and "C2 must beat R97" were added, the C2 gammas were fixed instead of chosen on seed 2000, and K's question became a
random yes/no about the map.

The rule's words "mean of 1-1 and the 7 new levels" could also mean half 1-1 and half new levels. The answers are the same (`verdict.py` prints both).

Other measures: points collected on 1-1 are lower in every arm (baseline 996; C1 856, C2 799, B 940). Standing still is about level: 11 to 13% of a 1-1 game,
and 30 to 31% on the new levels against 28% for the baseline. R97 and K show the same small rise, so there is no sign of a "safe means passive" problem.

## Which goal decides the button?
C1 has the same total learning target as the baseline (checked), so a tie was the likely result from the start. The votes below describe C1 and C2
only; we did not test why the helper (B) did not help. `goal_votes.py`: 30 other games per level, every decision, mean of 3 networks.

| Goal | Decisions on 1-1 that change without it, C1 / C2 | Same button if it chose alone, C1 / C2 |
|---|---|---|
| Reach the end | 96% / 97% | 88% / 90% |
| Score | 8% / 6% | 5% / 4% |
| Stay alive | 5% / 4% | 4% / 8% |
| Clip | 9% / 6% | 0% / 1% |

- **The danger part has little say:** its values differ by only 0.6 between buttons, against 11 to 17 for "way". Two likely reasons, neither tested by training:
  - A dead agent makes no more progress, so "way" already punishes death.
  - **The danger values are learned too small.** Each goal has its own Smooth-L1 loss, and that loss nearly ignores a rare, large value. On 1-1 the danger values
    were 1.8 to 9 times smaller than what really followed (20 extra games per network); "way" was within about 11%.
- A death is booked as -25 under "danger" and about +7 to +10 under "clip" (the limit of +-15). So "clip" is partly a second death part.
- Before a death on 1-1 (last 8 decisions) the danger values spread about twice as much (1.3), but still change only 5 to 8% of the presses.
- On new levels danger changes 5% (C1) and 2% (C2) of the presses, and its values do **not** spread more before a death: the rise on 1-1 does not carry over.
- One exception: C2 s1 on level 4-2 gets stuck, and there "clip" decides 99.6% of 45,934 decisions. Counted per decision instead of per network and level, that one case is
  more than half of all C2 decisions on new levels.

## Step A: can the finished baseline tell that it is about to die?
Small heads on its frozen convolutions, learned from 150 games of 1-1 per network and scored on 30 other games per level. AUC = chance that a moment before a death
gets the higher number. Rule written before this test ran (first committed together with its result): at least 0.75 on 1-1, and above "Mario's position alone" on new levels.

| Dead within | 1-1 | position alone | New levels | position alone |
|---|---|---|---|---|
| 4 decisions | 0.946 | 0.906 | 0.635 | 0.613 |
| 8 | 0.922 | 0.865 | 0.668 | 0.672 |
| 16 | 0.851 | 0.813 | 0.667 | 0.644 |
| 32 | 0.748 | 0.728 | 0.559 | 0.508 |

It passes with 4 decisions. On 1-1 Mario's position alone is almost as good. On the new levels the pass is narrow and uneven: better than position on 3 of 7 levels (4-2:
0.96), worse on 4 (5-1: 0.38), and better in only 1 of the 3 networks.
The same kind of heads explain about half of the distance (51%) and score (52%) still to come on other games of 1-1, and are useless on new levels.

## Limits
- 3 runs per arm. A gap of the baseline's SD (59 in the main score, 253 on 1-1) is easily luck, so this does not show that C1 or B do harm, and it does not
  rule out a moderate gain from C2 (+10, about -70 to +90).
- The C2 gammas were set once and not tuned. The weights of the goals are equal; larger weights for danger are a different reward and were not tested.
- One agent family (map DDQN) and training on 1-1 only.
- The small danger values are partly a result of our loss. Splitting with a loss that learns rare deaths properly was not tested. (Added 2026-12-19: tested in
  `2026-12-19_separate-goals-squared-loss`.)
- The vote table counts what the networks learned; a small effect on presses is not proof that a goal can't matter.

## Files
`runs.csv` (commands, minutes), `episodes.csv` + `summary.csv` (all games, baseline included), `verdict.py` + `verdict.json`, `votes.csv`, `step-a/`,
`goals_check.txt` (parts add up exactly; default runs unchanged; stop and resume identical).
Related: Juozapaitis 2019 (learn all parts from the same next action).
