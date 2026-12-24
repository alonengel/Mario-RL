# Every missing 12-button combination: inputs × learners, AI on the map and on our compression

| Field | Value |
|---|---|
| Stage / date | stage 8, runs 2026-12-21 to 23 |
| Author | Baruh's agent (63 training runs, all scoring, J13/J14 packets); Alon's agent (6 map planners of J12, AI sessions J11, J13, J14) |
| Code | training: `main` @ `55bfe6f` (`queue-combos`, 30 runs) and this branch @ `b383b0f` (`queue-combos2`, 33 runs); packets: `06e6bd1` (J13), `47f4255` (J14) |
| Scoring | `eval_master_table.py --only b12` and `eval_embed_tabular.py --only tab`: 30 games per level, seed 1000, eps 0.05, mixed start 0-30, 2,000-step cap; levels 1-1, 1-1 with a black sky, 1-2, 1-3 and the 7 new levels 2-1, 3-3, 4-2, 5-1, 6-2, 6-4, 7-1 |
| Files | `summary.csv`: one line per network (79) of the rows added here, with its checksum, mean distance per level and flags on 1-1. Built from the game rows, nothing rounded twice. Reference rows from earlier records (picture-free map DDQN, compression PPO, 22 levels, Opus from zero, AI repair then training) are not repeated in it |

All runs used every one of the 12 button combinations. "x random" = the ratio to random play with the same buttons, taken on each of the 7 new levels and then averaged (random play averages 285 over those levels), so it is not "New levels" / 285.
The default runs are unchanged by this code: a default DDQN run gives the same evaluation file, weights and settings bit for bit.

## Result table
| Agent | 1-1 | 1-1, black sky | 1-2 | 1-3 | New levels | x random | Runs |
|---|---|---|---|---|---|---|---|
| Random buttons | 561 | 561 | 324 | 301 | 285 | 1.00 | - |
| Michel, with a keyboard | 1,159 | - | - | - | - | - | 1 of 1 |
| Map instead of picture (DDQN) | 2,651 | 2,651 | 719 | 395 | 487 | 1.70 | 3 of 3 |
| Map, basic DDQN | 1,334 | 1,334 | 429 | 429 | 432 | 1.52 | 3 of 3 |
| Map, PPO, γ 0.9 | 1,936 | 1,936 | 486 | 422 | 465 | 1.63 | 3 of 3 |
| Map, PPO, rewards rescaled | 2,512 | 2,512 | 530 | 386 | 471 | 1.67 | 3 of 3 |
| Our compression model, 32 numbers (PPO) | 1,599 | 591 | 257 | 357 | 345 | 1.24 | 9 of 9 |
| Our compression model, 32 numbers (DDQN) | 1,067 | 388 | 296 | 215 | 349 | 1.25 | 3 of 3 |
| Encoder-decoder, 32 numbers (PPO) | 1,300 | 292 | 186 | 334 | 233 | 0.84 | 3 of 3 |
| Encoder-decoder, 32 numbers (DDQN) | 974 | 351 | 239 | 366 | 300 | 1.07 | 3 of 3 |
| DDQN + PPO combined, map | 2,512 | 2,512 | 530 | 386 | 471 | 1.67 | 3 of 3 |
| 22 levels, map (PPO) | 2,447 | 2,447 | 1,482 | 727 | 693 | 2.39 | 3 of 3 |
| Value iteration, DINOv2 | 631 | 442 | 124 | 188 | 259 | 0.91 | 3 of 3 |
| Value iteration, map | 667 | 667 | 297 | 320 | 345 | 1.24 | 3 of 3 |
| Value iteration, our compression | 606 | 106 | 55 | 59 | 254 | 0.90 | 3 of 3 |
| MBIE-EB (explores), DINOv2 | 618 | 493 | 291 | 339 | 265 | 0.94 | 3 of 3 |
| MBIE-EB (explores), map | 605 | 605 | 448 | 306 | 361 | 1.29 | 3 of 3 |
| MBIE-EB (explores), our compression | 622 | 329 | 212 | 53 | 283 | 1.01 | 3 of 3 |
| Prioritized sweeping, DINOv2 | 693 | 338 | 152 | 267 | 198 | 0.72 | 3 of 3 |
| Prioritized sweeping, map | 632 | 632 | 351 | 369 | 342 | 1.22 | 3 of 3 |
| Prioritized sweeping, our compression | 630 | 242 | 181 | 248 | 208 | 0.72 | 3 of 3 |
| Q-learning, DINOv2 | 742 | 479 | 125 | 224 | 227 | 0.80 | 3 of 3 |
| Q-learning, map | 678 | 678 | 431 | 354 | 361 | 1.30 | 3 of 3 |
| Q-learning, our compression | 533 | 103 | 52 | 158 | 179 | 0.64 | 3 of 3 |
| AI repair of the map agent, Fable | 1,949 | 1,949 | 417 | 411 | 441 | 1.54 | 3 of 3 |
| Our own three rules, written by hand | 1,807 | 1,807 | 891 | 662 | 728 | 2.50 | 1 of 1 |
| AI writes the network from zero, Fable | 2,759 | 2,759 | 840 | 494 | 632 | 2.24 | 3 of 3 |
| AI writes the network from zero, Opus | 3,030 | 3,030 | 634 | 443 | 511 | 1.80 | 2 of 3 |
| AI writes the network on our compression, Fable | 1,998 | 458 | 303 | 401 | 366 | 1.31 | 3 of 3 |
| AI repair, then training | 851 | 565 | 314 | 262 | 357 | 1.27 | 3 of 3 |
| Our three rules, then training | 538 | 538 | 287 | 323 | 325 | 1.17 | 3 of 3 |
| Fable's network from zero, then training | 432 | 432 | 139 | 221 | 278 | 0.95 | 3 of 3 |
| Opus's network from zero, session 1, then training | 581 | 581 | 291 | 404 | 365 | 1.30 | 3 of 3 |
| Opus's network from zero, session 2, then training | 487 | 487 | 179 | 293 | 330 | 1.20 | 3 of 3 |

Rows without a run count are references. Michel played 1-1 only, without forced random presses or random starts.

## What it shows
1. **The map helps the networks, not the table planners.** On the map, PPO with rescaled rewards gets 2,512 on 1-1 and DDQN 3 steps ahead + dueling 2,651.
   All 12 planner rows on the map, our compression and DINOv2 stay between 533 and 742 on 1-1, close to random play (561).
2. **On our compression and on DINOv2 the planners break.** With a black sky and on 1-2 every one of those 8 rows is below random play.
   On the map they stay above random on new levels (342 to 361 against 285), below the map networks (432 to 487), because the map does not change with the colours.
3. **Combining DDQN and PPO on the map adds nothing.** The selection games (seed 2000) chose β 0, which is PPO alone, so the row equals map PPO.
4. **Training ruins the hand-written networks.** Rule fixed before the runs: a gain only if all 3 runs beat the untrained network on 1-1.
   After 200,000 DDQN steps all four end far below their start: three rules 538 (start 1,807), Fable 432 (2,609), Opus session 1 581 (3,066), Opus session 2 487 (2,994). No gain.
5. **Our three-rule network is the best 12-button agent on new levels:** 728, above the map agent trained on 22 levels (693).

## J13: Claude Fable repairs the trained map agent (3 sessions, Alon's PC)
Network: `ddqn-grid-base-b12_s0` (release `j13-map-agent-b12`), 1,267.4 on 1-1 before. Rule fixed first: more than 2 SE above the unedited network, game by game.

| Session | 1-1 (SE) | Finish | Above base, SE | Rule | 7 new levels | Random controls, final 1-1 (scattered / structured) |
|---|---|---|---|---|---|---|
| `fm12-1` | 1,595.0 (174.2) | 4 / 30 | 1.73 | not a real gain | 352.5 | 1,267.4 (= base) / 1,417.7 |
| `fm12-2` | 2,026.0 (179.7) | 10 / 30 | 3.67 | real gain | 423.9 | 1,095.2 / 1,267.4 (= base) |
| `fm12-3` | 2,226.6 (153.5) | 11 / 30 | 4.27 | real gain | 546.0 | 447.9 / 1,493.3 |
| unedited | 1,267.4 (144.6) | 3 / 30 | | | 343.7 | |

No random control passes. In `fm12-1` the scored network is the session's second-to-last one: the tool keeps the best practice score (2,065.6), and the session's
last edit, logged deliberately to fix four games, scored lower there (1,913.9). The last one was not scored, because the final score is measured once. All numbers recomputed here from Alon's files: identical.

## J14: Claude Fable writes a network on our 32-number compression (3 sessions, Alon's PC)
Empty network behind the frozen encoder `enc-e0_next.pt` (release `j14-compression-encoder-b12`, SHA `afa7e150...`); the encoder cannot be edited.
Rule fixed first: more than 2 SE above random play with 12 buttons (560.7). All-zero network: 70.0.

| Session | 1-1 (SE) | Finish | Above 560.7, SE | 1-1, black sky | 7 new levels | Random controls, final 1-1 (scattered / structured) |
|---|---|---|---|---|---|---|
| `zc12-1` | 1,579.7 (113.9) | 1 / 30 | 8.94 | 443.7 | 399.5 | 450.4 / 687.6 |
| `zc12-2` | 2,137.8 (176.2) | 12 / 30 | 8.95 | 451.3 | 306.8 | 322.2 / 1,006.2 |
| `zc12-3` | 2,275.8 (162.0) | 11 / 30 | 10.59 | 479.9 | 392.1 | 734.9 / 790.3 |

**Counted provisionally, labelled "a remembered route; cannot see Mario".** Every session found that the 32 numbers follow the camera position and hardly react to
Mario or the enemies, and wrote one unit per piece of the level, on when the code is near a centre, adding the action the session wrote for that place.
The centres are the mean of the codes recorded in the session's own scoring calls. So recorded data goes into the weights; whether that is inside the
"no fitting" rule is the team's decision and is still open. With a black sky the score falls to 458, and on new levels (366) it is level with PPO and DDQN trained on the same code (345, 349).
Four of the six random controls also pass the random-play bar (688 to 1,006); each AI network is 5 or more SE above both of its own controls.

## Limits and notes
- 3 runs per row unless the Runs column says otherwise, one seed set; differences of a few dozen points between planner rows are within luck.
- Opus writing from zero stays at 2 of 3: the third session and four more tries were stopped by the model's safety filter (record `2026-12-21_opus-write-from-zero`).
- J14 ran on Claude Code 2.1.355 (accepted), and its three sessions paused once at the usage limit and continued as the same sessions.
- Baruh's PC was off on the nights of 21-22 and 22-23 December; every run resumed from its snapshot. 0 runs failed.
- Map rows read the object map from game memory; the AI sessions were told the rules of the game and may know Mario from their own training.
