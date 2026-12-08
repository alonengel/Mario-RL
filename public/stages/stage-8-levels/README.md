# Stage 8: train on many levels, test on unseen ones

Written 2026-12-08, before any result. Everything so far trained on one level (or 4-6) and is a proof of concept.

**Question.** Does an agent trained on many levels play levels it never saw better than random play?

| | Levels |
|---|---|
| Train (22) | 1-1,1-2,1-3,1-4,2-2,2-3,2-4,3-1,3-2,3-4,4-1,4-3,5-2,5-3,5-4,6-1,6-3,7-2,7-3,8-1,8-2,8-3 |
| Test (7) | 2-1, 3-3, 4-2, 5-1, 6-2, 6-4, 7-1 |
| Unused (3) | 4-4, 7-4, 8-4 (mazes that loop until the right path is found) |

The split is that of [hongdp/CS221-super-mario](https://github.com/hongdp/CS221-super-mario), so our held-out result can be set beside theirs
(about 21-30% of a held-out level at 10M steps). It is a public student project, not a paper, with a different reward,
observation and evaluation, so the comparison is only rough.

| Arm | Sees | Trains on | Seeds | Where |
|---|---|---|---|---|
| many | picture | 22 levels | 0-2 | Baruh's PC |
| grid | object grid | 22 levels | 0-2 | Alon's node |
| one | picture | 1-1 only (control) | 0-2 | Alon's node |

All: PPO + reward normalization, gamma 0.99, 7 buttons including "nothing" (`--actions simple7`), 22 environments, 10M steps.
In **many** and **grid** each environment keeps one training level.

**Rules.** Final network only, scored once: 30 episodes per level, seed 1000, eps 0.05, mixed start 0-30, 2,000-step cap. Main score: mean over the
7 test levels of (mean max x / random play's mean max x on that level), both with the 7 buttons. Above 1 for every seed = it generalizes.
Nothing is chosen using a test level.

**Known weak points.** 6-4 resembles training level 1-4, so we also report the score without it. Our six-level agent trained on 2-1 and 4-2 and
5-1 and 6-1 were reserved for another test; neither network is used here. The object grid has been checked by eye only on 1-1, 1-2 and 1-3.

**Added 2026-12-08, before any test score:** one extra run of the picture arm with 12 buttons (`--actions complex12`, seed 0), as a pilot. It does not change the arms above.

**Added 2026-12-08, before any test score:** a fourth arm, **color**: as **many**, but in color (`--obs-type color`: 4 RGB frames, 12 channels), seeds 0-2.
