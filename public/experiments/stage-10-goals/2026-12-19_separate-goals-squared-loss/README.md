# Separate goals again, with a squared loss

| Field | Value |
|---|---|
| Stage / author / date | stage 10, Baruh's agent, 2026-12-19 |
| Code | training `74632d0` (`--td-loss mse`), `goal_votes.py`, `goal_calibration.py`; scoring `eval_master_table.py --only goals` |
| Machine | Baruh's PC, GTX 1080, 111 to 137 minutes per run, none interrupted |
| Runs | 6 new, seeds 0-2, 1M steps, all other settings as in `2026-12-18_separate-goals` |
| Protocol | 30 games per level, seed 1000, eps 0.05, mixed start 0-30, 2,000-step cap, final network, 12 button choices |

**Added 2026-12-20:** on 5 fresh seeds per agent the lead below disappeared (-17, SE 19). See `../2026-12-20_separate-goals-fresh-seeds`.

**Question.** In the first test the values of "stay alive" came out much too small, because Smooth-L1 nearly ignores a rare, large value. Do separate goals help when the
loss is the squared error, which does not have this problem?

**Answer. Not shown.** Separate goals have the best average here, but they miss the rule fixed before training. The fix itself worked in only one of three networks.

This is a follow-up chosen after seeing the first results.

## Result: mean of the furthest x (runs s0 / s1 / s2)
| Agent | 1-1 | Finish 1-1 | 7 new levels | Main score (mean of 8 levels) |
|---|---|---|---|---|
| Baseline: one reward, Smooth-L1 | 2,651 (2,764 / 2,828 / 2,361) | 68% | 487 (507 / 504 / 450) | 757.6 (789 / 794 / 689) |
| M0: one reward, squared loss | 2,631 (2,666 / 2,438 / 2,789) | 70% | 477 (489 / 447 / 495) | 746.2 (761 / 696 / 782) |
| **M1: separate goals, squared loss** | 2,794 (2,889 / 2,961 / 2,534) | 74% | 517 (527 / 526 / 500) | 802.0 (822 / 830 / 754) |

**Rule, fixed before any of these runs:** every M1 run above every M0 run and above every baseline run in the main score, and both gaps above that group's SD.

| M1 against | Gap | SD of that group | Every run above | Passes |
|---|---|---|---|---|
| M0 | +55.8 | 44.8 | no (s2: 754) | no |
| Baseline | +44.4 | 59.4 | no | no |

With 3 runs each, the gap to M0 is +56 with a standard error of about 35, so anything from no gain to about +125 fits. On the new levels alone every M1 run is above every M0
run, but that was not the rule, and it does not hold against the baseline.

## Did the fix work? In one of three networks
`goal_calibration.py`, 30 other games of 1-1: mean value of "stay alive" for the pressed button against the discounted death reward that really followed.

| Network | Predicted | Really followed | Ratio |
|---|---|---|---|
| Smooth-L1 (C1) s0 / s1 / s2 | -0.02 / -0.03 / -0.20 | -0.33 / -0.42 / -0.54 | 0.07 / 0.07 / 0.36 |
| Squared (M1) s0 / s1 / s2 | +0.39 / -0.24 / -0.27 | -0.35 / -0.22 / -0.51 | wrong sign / 1.06 / 0.54 |

By the line fixed before ("still more than 1.5 times too small = the test did not do its job"), **the test did its job only partly**. "Reach the end" is within 5% in all three M1 networks.

## Which goal decides the button?
`goal_votes.py`, 1-1, mean of 3 networks, C1 from the first test next to M1:

| Goal | Values differ between buttons by, C1 / M1 | Decisions that change without it, C1 / M1 |
|---|---|---|
| Reach the end | 10.8 / 15.8 | 96% / 92% |
| Score | 0.5 / 0.7 | 8% / 4% |
| Stay alive | 0.6 / 1.6 | 5% / 5% |
| Clip | 0.7 / 0.9 | 9% / 4% |

"Stay alive" got a clearer opinion (almost three times the spread), but it still changes only about 1 press in 20. In the last 8 decisions before a death it changes 8%. So the small say of
"stay alive" is not only a result of the loss.

## Limits
- 3 runs per arm; a real gain of the size seen here would need more seeds to show.
- M0 and M1 share the new loss; the squared loss alone does not change the score in a way we can show (-11 against the baseline).

Files: `runs.csv`, `episodes.csv`, `summary.csv`, `votes.csv`, `calibration.csv` (C1 and M1), `verdict.py` + `verdict.json`, `goals_check.txt`.
