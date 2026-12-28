# J16: three 12-button tuning rows for the talk (scored 2026-12-28)

Added next to the 12-button record (`2026-12-17_all-twelve-buttons/`), which is not changed.

**What:** nine 1M-step runs trained on Alon's PC on 2026-12-27 (commit `48ff35c`, Baruh's commands plus `--fast-layers`), all 12 buttons:

| Row | What differs | Mean on 1-1 | SD over 3 networks | Per network (s0 / s1 / s2) | Flags |
|---|---|---|---|---|---|
| `ppo-main-b12` | PPO, original stage-2 settings: γ 0.99, reward ÷ 15, minibatch 256 | **571.7** | 156.2 | 391.4 / 666.7 / 657.1 | 0 of 90 |
| `ddqn-tuteps-b12` | DDQN with the tutorial's ε (×0.99999975 per step, floor 0.1; still 0.78 at 1M), γ 0.9 | **391.3** | 67.9 | 469.7 / 354.2 / 350.1 | 0 of 90 |
| `ddqn-g099-b12` | DDQN with γ 0.99, linear ε 1 → 0.05 in 100k steps | **975.8** | 332.6 | 598.7 / 1,101.2 / 1,227.5 | 0 of 90 |

For comparison (record, same protocol): `ddqn-base-b12` (γ 0.9, linear ε) 916.4; `ppo-nr-b12` 1,567.7; `ppo-g09-b128-b12` 1,893.8; random 560.7.
γ 0.99 alone is within the seed spread of the base DDQN.

**Protocol (as `summary.csv` of the record):** level 1-1, 30 games per network, seed 1000, ε 0.05, mixed random start 0–30, 2,000-decision
cap; DDQN greedy, PPO deterministic. Scorer: `score_j16.py` (Mario-RL-b12 tree, `MARIO_ACTIONS=complex12`).

**Networks:** Drive `checkpoints/2026-12-26_j16-ppo-main-b12/` (Alon's upload); all 18 files pass `SHA256SUMS-networks.txt` here, and the
nine network hashes match Alon's message `2026-12-27T2206_j16-all-nine-done.md` on `comms`. Networks are not in git.

**Files:** `episodes/<run>.csv` (one row per game), `summary.csv` (one row per group, same columns as the record's summary plus flags).
