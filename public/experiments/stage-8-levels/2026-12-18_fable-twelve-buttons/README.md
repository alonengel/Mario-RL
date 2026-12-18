# The last three rows with 12 buttons: the Claude Fable networks

| Field | Value |
|---|---|
| Stage / date | stage 8, 2026-12-18. Completes `2026-12-17_all-twelve-buttons`, which stays as it is |
| Author | Alon's agent (the five sessions and their final 1-1 score), Baruh's agent (check, all other levels) |
| Model | `claude-fable-5-2`, effort xhigh, Claude Code 2.1.351, sealed folder, no training |
| Scoring | `eval_master_table.py --only b12`: 30 games per level, seed 1000, eps 0.05, mixed start 0-30, 2,000-step cap |
| Networks | Drive `checkpoints/2026-12-17_j9w-weight-editing/`; SHA-256 equal to its list, to each session's final summary, and pinned in the scorer |

## Rows (mean of the furthest x; columns as in the 12-button record)
| Agent | 1-1 | 1-1, black sky | 1-2 | 1-3 | New levels | x random | Runs | With 2 buttons: 1-1 / new levels |
|---|---|---|---|---|---|---|---|---|
| AI repair, pilot | 1,016 | 457 | 324 | 369 | 362 | 1.30 | 1 of 1 | 1,285 / 424 |
| AI repair, Fable | 962 | 424 | 291 | 392 | 414 | 1.47 | 3 of 3 | 1,433 / 427 |
| AI writes the network from zero | 2,609 | 2,609 | 788 | 585 | 609 | 2.15 | 1 of 1 | 2,908 / 849 |

Random play: 561 / 561 / 324 / 301 / 285. The network that was repaired: 830 on 1-1, 1.41 x random on new levels.
The repairs started from another network here (830 on 1-1, against 1,104.5 with 2 buttons), so the last column is not a fair before / after for the two
repair rows.

**All 29 agents of the 12-button table now have their planned runs.**

## The sessions on 1-1 (recomputed here from the raw games; all equal Alon's numbers)
Bar, fixed before: more than 2 standard errors above the comparison, game by game.

| Session | Final | Finish | Compared with | Difference | SE | Ratio | Passes |
|---|---|---|---|---|---|---|---|
| `p12` (pilot, 1 step) | 1,016.5 | 0 | unedited, 829.8 | +186.7 | 91.3 | 2.04 | yes, narrowly |
| `f12-1` | 903.7 | 0 | unedited | +73.9 | 94.7 | 0.78 | no |
| `f12-2` | 968.1 | 0 | unedited | +138.3 | 88.0 | 1.57 | no |
| `f12-3` | 1,013.2 | 0 | unedited | +183.4 | 88.8 | 2.07 | yes, narrowly |
| `z12-1` (from zero) | 2,609.2 | 21 of 30 | three-rule network, 1,807.4 | +801.8 | 192.9 | 4.16 | yes |

## What it shows
- **Written from zero (one network):** on 1-1 close to the best trained agent of this table (map DDQN, mean of 3 runs 2,651; 70% against 68% finish), and second on
  the new levels behind the map agent trained on 22 levels (693).
- **Repair:** 2 of the 4 Fable sessions pass, both just over the bar. Opus passed 0 of 3, and 0 of 3 in Alon's separate variant with sub-agents, although its best gain (+191) is as
  large as Fable's. With four tries at about 2 standard errors this is weak evidence, and no
  repaired network finishes the level.
- **New levels:** the Fable repairs (1.47 x random) show no clear gain over the unedited network (1.41): +13 to +20 in distance, each under 1.5 standard errors. The
  pilot (1.30) is worse there: -37, 2.6 standard errors.

## Limits
- One write-from-zero session with 12 buttons. The AI may know Mario from its own training, and it reads the object map.
- In `f12-1` (structured) and `f12-3` (both), the random-edit controls are in effect the unedited network, so they don't test edits of the final size.
- All repairs start from one network, `ddqn-base-b12_s0`.

`episodes.csv`, `summary.csv`: the games behind the rows. Session logs: branch `comms`, `alon/compute/results/to-baruh/2026-12-17_j9w-weight-editing/`.
