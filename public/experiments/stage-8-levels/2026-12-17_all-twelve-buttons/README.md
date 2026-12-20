# Every agent again, with all 12 button choices

| Field | Value |
|---|---|
| Stage / date | stage 8, 2026-12-15 to 17. Adds to the earlier records; none of them is changed |
| Author | Baruh's agent, with Alon's agent (18 of the 80 runs, all AI repair sessions) |
| Question | Do the agents of our results table get better with the full controller (12 choices) in place of 2 or 7? |
| Training code | `079b7fb` (64 runs) and `48ff35c` (16 DDQN and PPO runs; the files they use are the same in both). The settings of each agent's original run plus `--actions complex12`, with one exception under Limits. Every command is in `runs.csv` |
| Scoring code | `public/project/scripts/eval_master_table.py --only b12`, `eval_embed_tabular.py --actions complex12 --only tab`, `eval_hybrid.py --actions complex12`; Laya: `eval_decision_model.py --actions complex12 --decider laya` |
| Machines | Baruh's PC (GTX 1080, cu126, torch 2.14.0) and Alon's node (RX 7900 XTX); per run in `runs.csv` |
| Protocol | 30 games per level, seed 1000, eps 0.05, mixed start 0-30, 2,000-step cap; final network, scored once |
| Heavy outputs | Baruh's PC: `runs/j9-twelve-buttons/`; Alon's networks: releases `j9-21-23-ppo-nr-b12`, `j9-alon-networks-b12`, `j9w-opus-networks-b12` |

**State: 26 agents done, 3 rows open.** The pilot repair, the Fable repairs and the network written from zero need Claude Fable
sessions that have not run yet.

## Results

Mean of the furthest x. "New levels" = 2-1, 3-3, 4-2, 5-1, 6-2, 6-4, 7-1; "x random" = mean over those levels of agent / random play
with the same 12 buttons. Last column: the same agent with its original buttons, 1-1 / new levels (number of choices).

| Agent | 1-1 | 1-1, black sky | 1-2 | 1-3 | New levels | x random | Runs | Before |
|---|---|---|---|---|---|---|---|---|
| Random buttons | 561 | 561 | 324 | 301 | 285 | 1.00 | - | 845 / 407 (2) |
| Basic DDQN | 916 | 281 | 162 | 401 | 324 | 1.15 | 3 of 3 | 1,122 / 402 (2) |
| DDQN, 3 moves ahead + dueling | 2,349 | 467 | 319 | 401 | 331 | 1.20 | 3 of 3 | 1,471 / 414 (2) |
| Map instead of picture (DDQN) | 2,651 | 2,651 | 719 | 395 | 487 | 1.70 | 3 of 3 | 2,264 / 517 (2) |
| PPO, γ 0.9 | 1,894 | 623 | 345 | 420 | 427 | 1.53 | 3 of 3 | 1,912 / 418 (2) |
| PPO, rewards rescaled | 1,568 | 1,037 | 321 | 393 | 392 | 1.40 | 3 of 3 | 1,740 / 370 (2) |
| PPO on 6 levels | 1,971 | 1,007 | 448 | 319 | 396 | 1.46 | 3 of 3 | 1,616 / 435 (2) |
| Our compression model, 32 numbers (PPO) | 1,599 | 591 | 257 | 357 | 345 | 1.24 | 9 of 9 | 1,686 / 344 (2) |
| DDQN + PPO combined | 1,764 | 880 | 332 | 379 | 378 | 1.36 | 3 of 3 | 1,901 / 387 (2) |
| Picture, level 1-1 only, 10M steps (PPO) | 2,048 | 961 | 412 | 408 | 392 | 1.40 | 3 of 3 | 2,182 / 400 (7) |
| 22 levels, picture (PPO) | 1,914 | 1,007 | 1,117 | 715 | 489 | 1.75 | 3 of 3 | 2,041 / 445 (7) |
| 22 levels, color (PPO) | 2,330 | 1,138 | 1,495 | 713 | 475 | 1.69 | 3 of 3 | 2,315 / 447 (7) |
| 22 levels, map (PPO) | 2,447 | 2,447 | 1,482 | 727 | 693 | 2.39 | 3 of 3 | 2,576 / 658 (7) |
| Box solver | 1,365 | 1,365 | 438 | 435 | 364 | 1.31 | 3 of 3 | 2,606 / 354 (2) |
| Value iteration, shrunken picture | 681 | 195 | 132 | 279 | 229 | 0.82 | 3 of 3 | 896 / 357 (2) |
| Value iteration, encoder-decoder | 712 | 232 | 156 | 244 | 235 | 0.86 | 3 of 3 | 724 / 391 (2) |
| Value iteration, DINOv2 | 631 | 442 | 124 | 188 | 259 | 0.91 | 3 of 3 | 738 / 385 (2) |
| MBIE-EB (explores), shrunken picture | 570 | 470 | 291 | 241 | 337 | 1.20 | 3 of 3 | 834 / 336 (2) |
| MBIE-EB (explores), encoder-decoder | 668 | 523 | 305 | 287 | 256 | 0.91 | 3 of 3 | 891 / 358 (2) |
| Prioritized sweeping, shrunken picture | 677 | 273 | 151 | 327 | 293 | 1.04 | 3 of 3 | 788 / 353 (2) |
| Prioritized sweeping, encoder-decoder | 821 | 139 | 193 | 154 | 228 | 0.83 | 3 of 3 | 844 / 368 (2) |
| Q-learning, shrunken picture | 636 | 326 | 166 | 318 | 276 | 1.00 | 3 of 3 | 887 / 347 (2) |
| Q-learning, encoder-decoder | 750 | 284 | 143 | 107 | 234 | 0.84 | 3 of 3 | 798 / 346 (2) |
| Value iteration, shrunken picture, γ 0.99 | 555 | 163 | 93 | 147 | 225 | 0.80 | 3 of 3 | 812 / 345 (2) |
| Ready-made decision model (Laya) | 470 | 470 | 291 | 333 | 345 | 1.24 | 1 of 1 | 400 / 338 (7) |
| AI repair, pilot | - | - | - | - | - | - | 0 of 1 | 1,285 / 424 (2) |
| AI repair, Opus | 939 | 641 | 296 | 398 | 402 | 1.42 | 3 of 3 | 1,277 / 425 (2) |
| AI repair, Fable | - | - | - | - | - | - | 0 of 3 | 1,433 / 427 (2) |
| AI writes the network from zero | - | - | - | - | - | - | 0 of 1 | 2,908 / 849 (2) |
| AI repair, then training | 851 | 565 | 314 | 262 | 357 | 1.27 | 3 of 3 | 1,492 / 407 (2) |

"PPO on 6 levels": the new-level cells leave out 2-1 and 4-2, two of its training levels.

## What it shows
- **No general gain.** On 1-1, DDQN with 3-step rewards and dueling rose from 1,471 to 2,349, the map DDQN from 2,264 to 2,651 and PPO
  on 6 levels from 1,616 to 1,971. The 22-level color agent stayed level (2,315 to 2,330), and so did PPO with γ 0.9 (1,912 to
  1,894). The other trained networks fell, including the 22-level picture and map agents.
- **AI repair** starts from another network here (829.8, against 1,104.5 with 2 buttons), so its two rows are not a fair before / after.
- **All 11 table planners scored lower on 1-1**, the box solver by almost half (2,606 to 1,365).
- **New levels:** with 22 training levels the distance is slightly larger than with 7 buttons: map 693 (658), picture 489 (445), color
  475 (447). The map agent is our best trained agent there.
- **Do not compare "x random" between button sets.** Random play gets 285 on the new levels with 12 buttons, 369 with 7 and 407 with 2,
  so the ratio rises without better play. Compare distances.

## AI repair (J9w) and repair, then training
Start: `ddqn-base-b12_s0` (829.8 on 1-1). Bar, fixed before: more than 2 standard errors above it, game by game, on 30 new games.

| Session | 1-1 | Difference | SE | Ratio | Passes |
|---|---|---|---|---|---|
| `o12-1` | 982.2 | +152.4 | 78.2 | 1.95 | no |
| `o12-2` | 835.8 | +6.0 | 83.2 | 0.07 | no |
| `o12-4` | 998.5 | +168.7 | 104.3 | 1.62 | no |

- `o12-3` is void: the model's safety filter ended it before any edit; `o12-4` replaces it.
- The row's 1.42 x random on new levels is not a gain: the unedited network has 1.41.
- `o12-4` wrote 15 what-if scripts that print how a change would shift recorded decisions. None chose a value or saved a network.
- The structured random control shuffles 12 output rows here, so it can't be compared with the 2-button one.
- Alon's own variant, a separate method (Opus with sub-agents): `u12-1` +191.1 (SE 102.9), `u12-2` +56.4 (72.5), `u12-3` +152.1 (83.3). 0 of 3 pass.

**Repair, then training (200k steps, seeds 100 / 101 / 102), final score on 1-1:**

| Start | Runs | Mean | SD |
|---|---|---|---|
| Opus repair (`o12-4`, best practice score) | 880.3 / 758.0 / 916.0 | 851.5 | 82.9 |
| No edit | 798.6 / 1,006.9 / 911.5 | 905.7 | 104.3 |
| Random edit of the same size | 1,150.2 / 983.1 / 939.6 | 1,024.3 | 111.2 |

Rule fixed before: every repaired run above every run of the other start, and a gap above its SD. It fails against both: **no
detectable benefit**.

## Limits
- 3 runs per agent (9 for the compression model: 3 encoders x 3 seeds; 1 for Laya), on two computers. The repair row is 3 sessions that
  all start from one network, `ddqn-base-b12_s0`.
- The original "PPO, rewards rescaled" and "PPO on 6 levels" runs used `--fused-adam`; `ppo-nr-b12` and `ppo-ml6-b12` did not. It is a
  faster implementation of the same update, but not a bit-identical one.
- 17 runs were interrupted and continued: 9 by two PC shutdowns, 8 by a planned stop of the queue (`runs.csv`, column `interrupted`).
  `ddqn-base-b12_s1` had no save yet and started again from 0. `tabB-down16-b12_s0` to `s2` and `tabC-down16-b12_s0` to `s2` don't
  continue bit for bit.
- DDQN + PPO: the weight beta was chosen again on seed 2000 and landed on 2, the edge of the grid (0, 0.5, 1, 2).
- Compression model: the two PPO agents that supplied its practice pictures were final networks; the original used best checkpoints.
- `ppo-many22-b12_s0` is from 2026-12-10 and is not in `runs.csv`. Its 1-1 score is in `other-sources/`, the rest in
  `2026-12-10_master-table`.
- Map agents, the box solver and Laya read game memory, so the black sky changes nothing for them.

## Files
`runs.csv` (80 runs: computer, commit, interrupted or not, command), `episodes.csv` + `summary.csv` + `repro.csv` (networks, box solver, AI repair),
`table-solvers/`, `ddqn-ppo-beta/`, `other-button-sets/` (2- and 7-button cells that were missing), `other-sources/` (random play and Laya
with 12 buttons, 1-1 of `ppo-many22-b12_s0`).
