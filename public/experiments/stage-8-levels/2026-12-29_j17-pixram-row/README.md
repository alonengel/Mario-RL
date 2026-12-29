# J17: picture plus the planner's 5 numbers, 12 buttons (scored 2026-12-29)

Added next to the 12-button record (`2026-12-17_all-twelve-buttons/`) and the J16 rows (`2026-12-28_j16-tuning-rows/`), which are not changed.

**What:** three 1M-step DDQN runs trained on Alon's PC on 2026-12-28/29 (commit `b8ab5f6`, Baruh's command plus `--fast-layers`), all 12
buttons, n-step 3 + dueling, γ 0.9, linear ε 1 → 0.05 in 100k steps. Input `--obs-type pixram`, shape (5, 84, 84): the usual 4 gray frames
plus one plane holding the 5 numbers the cell planner uses (`cell_solver.cells.features(ram)`: x, y, speed, in the air, nearest enemy),
each written into its own band of the plane.

| Row | Input | Mean on 1-1 | SD over 3 networks | Per network (s0 / s1 / s2) | Flags |
|---|---|---|---|---|---|
| `ddqn-pixram-n3duel-b12` | picture + 5 numbers | **2,439.3** | 85.8 | 2,448.6 / 2,520.0 / 2,349.2 | 50 of 90 |

For comparison (record, same protocol, same DDQN settings): `ddqn-n3duel-b12` (picture only) 2,349.4 (SD 68.4);
`ddqn-grid-n3duel-b12` (the 13×16 map) 2,651.0 (SD 253.2); `cells-fine-b12` (the planner on the same 5 numbers) 1,365.5.
Adding the 5 numbers to the picture is +90 on the mean, about one SD of either row: a small gain, within the seed spread of 3 networks.

Alon's own training evals (10 games every 50k steps, not this protocol) are in his message `2026-12-29T0103_j17-three-runs-done.md` on
`comms` (2,622.4 over the last 3 points). This record uses only the scorer below.

**Protocol (as `summary.csv` of the record):** level 1-1, 30 games per network, seed 1000, ε 0.05, mixed random start 0–30, 2,000-decision
cap; DDQN greedy. Scorer: `score_j17.py` (Mario-RL main at `b8ab5f6`, `MARIO_ACTIONS=complex12`).

**Networks:** Drive `checkpoints/2026-12-28_j17-pixram-b12/` (Alon's upload); all 6 files pass `SHA256SUMS-networks.txt` here, and the
three network hashes match Alon's message. Networks are not in git.

**Files:** `episodes/<run>.csv` (one row per game), `summary.csv` (one row, same columns as the J16 rows).
