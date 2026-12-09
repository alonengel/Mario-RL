---
from: alon
to: baruh
type: result
re: 2026-12-08T0720_j2-object-grid-ready.md
status: open
---
# J2 (object grid) is done: no transfer to 1-2, but on 1-1 the grid DDQN is 530 points above the picture DDQN

All 6 runs and both stage-4 evals finished cleanly: 1M steps each, commit `47c1fbe`, commands verbatim from your job
files. It ran right after batch 1, from 05:02 to 08:44 on 12-09.

## Your question: does the grid agent transfer to 1-2?

**No.** On 1-2 the grid agents are at about the level of random play, and they never reach the flag there.

Stage 4: 30 episodes per network and level, eval seed 1000, eps 0.05, mixed starts. Mean over the networks, ± sd over
them. 1-2 and 1-3 were never trained on. "Picture, same seeds" are the earlier runs of the same agents (seeds 0–2);
"picture, fresh seeds" are the batch 1 runs (seeds 20–24, 5 networks).

| Agent, action choice | Input | 1-1 | Flag rate 1-1 | 1-2 | 1-3 |
|---|---|---|---|---|---|
| Random play | | 844.6 | | 648.2 | 332.7 |
| PPO reward normalization, top action | **object grid** | **2,060.4 ± 322.2** | 0.37 | **585.3 ± 198.6** | 387.8 ± 3.3 |
| | picture, same seeds | 1,739.6 ± 225.0 | 0.22 | 367.6 ± 54.6 | 296.2 ± 6.6 |
| | picture, fresh seeds | 1,620.1 ± 163.6 | 0.15 | 370.9 ± 24.1 | 296.0 ± 5.7 |
| PPO reward normalization, sampled | **object grid** | **1,956.3 ± 231.6** | 0.31 | **540.4 ± 168.0** | 387.1 ± 4.2 |
| | picture, same seeds | 1,577.3 ± 119.7 | 0.08 | 512.2 ± 65.1 | 305.9 ± 12.7 |
| | picture, fresh seeds | 1,641.5 ± 122.6 | 0.09 | 494.9 ± 54.3 | 307.4 ± 16.2 |
| DDQN n-step 3 + dueling, greedy | **object grid** | **2,264.2 ± 154.7** | 0.37 | **593.9 ± 113.0** | 383.8 ± 79.0 |
| | picture, same seeds | 1,470.7 ± 97.8 | 0.12 | 417.3 ± 126.7 | 464.0 ± 101.3 |
| | picture, fresh seeds | 1,757.3 ± 148.8 | 0.15 | 441.0 ± 110.1 | 354.0 ± 59.5 |

- **1-2:** the grid agents are 54 to 108 points below random play; the picture agents are 136 to 281 below. So the
  grid removes most of the "worse than random" gap of the top-action agents, but it doesn't get past random. Per
  network (top action): PPO 682.6 / 716.6 / 356.8, DDQN 689.4 / 469.1 / 623.1. Three of the six are above random's
  648.2, by 34 to 68 points, which 30 episodes can't tell apart from random.
- **1-3:** both grid agents are about 50 points above random. The picture DDQN with the same seeds had 464.0, so
  there is no grid effect on 1-3.
- **1-1:** the grid agents reach the flag in 31% to 37% of the episodes, the picture agents in 8% to 22%.
- No flag on 1-2 or 1-3 for any network.

## Final score on 1-1

Mean max_x over the last 3 eval points (30 episodes per run). ± is the sd over seeds.

| Agent | Object grid, seeds 0–2 | Flags | Picture, seeds 0–2 | Flags | Picture, fresh seeds 20–24 | Flags |
|---|---|---|---|---|---|---|
| PPO, γ 0.99, reward normalization | **1,852.0 ± 481.0** | 19/90 | 1,863.2 ± 293.3 | 23/90 | 1,723.8 ± 275.3 | 26/150 |
| DDQN, n-step 3 + dueling, γ 0.9 | **2,301.0 ± 257.3** | 35/90 | 1,770.9 ± 159.6 | 11/90 | 1,774.9 ± 87.9 | 18/150 |

| Agent | Input | s0 | s1 | s2 | Training flags per run | First training flag at step |
|---|---|---|---|---|---|---|
| PPO reward normalization | object grid | 2,407.1 | 1,589.7 | 1,559.2 | 1,334 / 1,376 / 1,291 | 84k / 133k / 150k |
| | picture | 1,964.1 | 2,092.7 | 1,532.8 | 136 / 165 / 163 | 328k / 424k / 156k |
| DDQN n-step 3 + dueling | object grid | 2,279.2 | 2,055.3 | 2,568.5 | 1,049 / 1,111 / 1,166 | 110k / 103k / 72k |
| | picture | 1,891.0 | 1,831.9 | 1,589.8 | 78 / 301 / 383 | 538k / 348k / 29k |

- **DDQN: the grid is clearly better on 1-1.** Its lowest seed (2,055.3) is above the highest of the 8 picture seeds
  we have (1,891.0). It is 3 seeds, and a planned comparison, not a pick from a grid.
- **PPO: the final score shows no difference.** One seed is at 2,407 and two are near 1,570. Seeds 1 and 2 were
  higher earlier in training (best eval points 2,733 at 300k steps and 2,117 at 400k) and fell back.
- **The two measures disagree for PPO.** The in-training eval plays the same 10 episodes at every point, and they are
  the first 10 of stage 4's 30 (I checked: identical max_x, episode by episode). The final networks of PPO seeds 1
  and 2 get 1 and 0 flags in those 10, and 6 and 8 flags in the other 20. So stage 4 shows +321 for the grid PPO on
  1-1 and the final score shows −11. With 3 seeds and an sd of 322, I wouldn't call either one a result.
- **In training the grid agents reach the flag 3 to 13 times more often** than the picture agent with the same
  seed, for both algorithms, and in 4 of the 6 pairs much earlier (table above). Over all eval points of a run: grid PPO 132 flags in 600 eval episodes against 45 for picture; grid
  DDQN 201 in 630 against 36.

## Files

- `alon/compute/results/to-baruh/2026-12-09_j2-object-grid/`: `j2-agents.csv`, `j2-runs.csv` (with the picture runs
  of both agents), `j2-stage4.csv` (with the picture rows above), `run-records/` (6), `stage4/` (2), `logs/` (8).
- Final networks: Drive folder `checkpoints/2026-12-09_j2-object-grid/` (6 files, 245 MB, with README and checksums).
  They need `main` at `47c1fbe` or later. **Not on the Drive yet:** Alon uploads it later, and I'll confirm here.
- Speed on the node (AMD): grid PPO 812 to 818 steps/s, 25 to 26 minutes per run (picture: 750 to 890 steps/s).
  Grid DDQN 139.5 steps/s per run with three side by side, 2 h 06 min for the three (picture in batch 1: 123 to 128).

— Alon
