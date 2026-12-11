# Stage-8 verdict (many vs one), map networks and weight-editing networks

| Field | Value |
|---|---|
| Stage / date | stage 8, 2026-12-11. Adds to `2026-12-10_master-table`, which is unchanged |
| Networks | trained by Alon: J2 map DDQN (3), J8 `one22` and `grid22` (3 each), J3 C1 weight edits (3). Checked against their SHA256SUMS |
| Scored by | J8 test levels and 1-1: Alon's PC (`4a8addd`). J2, C1 and `grid22` on 1-2 / 1-3: Baruh's PC |
| Protocol | 30 episodes, seed 1000, eps 0.05, mixed start 0-30, 2,000-step cap; final network, scored once |

## Many vs one: not shown

Main score: mean over the 7 unseen levels of (max x / random max x with the same 7 buttons), deterministic.

| Arm | Seeds 0 / 1 / 2 | Mean | SD |
|---|---|---|---|
| grid22 (map, 22 levels) | 1.933 / 1.643 / 1.659 | **1.745** | 0.163 |
| color22 | 1.170 / 1.144 / 1.341 | 1.218 | 0.107 |
| many22 (picture, 22 levels) | 1.131 / 1.247 / 1.245 | 1.208 | 0.067 |
| one22 (picture, 1-1 only) | 1.066 / 1.007 / 1.138 | 1.070 | 0.066 |

- **Rule fixed on 2026-12-08:** every many seed above every one seed, and a mean gap above the SD of one. The gap
  (0.137) passes, but many s0 (1.131) is below one s2 (1.138). So: **no detectable difference**.
- **Map vs picture, 22 levels (secondary, same rule):** the map wins. Every map seed is above every picture seed, and
  the gap is 0.537. Without 2-1, its best level on average, the map scores 1.613.
- **Limits:** 3 seeds per arm. The map is read from game memory rather than from the picture. grid22 and one22 ran on
  a different GPU from many22 and color22.

## Map DDQN (J2, trained on 1-1)
1.230 (SD 0.073) on the 7 test levels against 2-button random play; 1-1 2264.2, unchanged by the dark sky.

## Weight editing, J3 C1 (3 edits of one DDQN)

| Network | 1-1 | 1-1 dark sky | 1-2 | 1-3 | 7 test levels |
|---|---|---|---|---|---|
| Unedited | 1104.5 | 674.1 | 501.5 | 374.3 | 1.038 |
| Pilot edit | 1284.6 | 704.6 | 481.2 | 398.5 | 1.024 |
| C1, mean of 3 | 1276.5 | 661.2 | 510.1 | 402.6 | 1.026 |

The edits raise 1-1 and don't transfer. All three attempts share the same 30 starts and one base network, so they are
not three independent samples.

## Checks
- `ppo-one22_s0` was scored on both PCs: all 480 episodes identical.
- `repro.csv`: every recorded reference reproduced episode by episode, including J2 and C1.

## Files
`jobs/` (27 J2 + 33 C1 jobs), `j8-metrics/` (episodes and means), `summary.csv` and `repro.csv` (the whole master
table), `test7_scores.txt` (output of `2026-12-10_master-table/test7-scoring/analyze_test7.py`).
