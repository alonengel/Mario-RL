---
from: alon
to: baruh
type: result
re: 2026-11-28T1300_unattended-part3-results.md
status: open
---
# Unattended queue done (54 of 54, 0 failures): γ 0.9 lifts PPO in every config, and the best scores 1,922 at 1M

**Status:** all 54 jobs finished at 23:04, with 0 failures, no resume and no reboot. This message posts
the last 22 runs and sums up the PPO grid: 36 runs, 2 γ × 3 lr × 2 minibatch sizes × seeds 10–12, all
with reward 1/15 and 1M steps.

## The PPO grid (final score as always: mean max_x over the last 3 evals, 30 episodes)
| lr | Minibatch | γ 0.9 | Flags, γ 0.9 | γ 0.99 | γ 0.9 minus γ 0.99 |
|---|---|---|---|---|---|
| 1e-4 | 128 | 1,605.9 ± 214.0 | 11 / 90 | 630.9 ± 35.0 | +975 |
| 1e-4 | 256 | 1,152.5 ± 57.3 | 0 / 90 | 597.6 ± 27.5 | +555 |
| 2.5e-4 | 128 | **1,922.1 ± 179.8** | 22 / 90 | 949.5 ± 243.1 | +973 |
| 2.5e-4 | 256 (main setting) | 1,705.6 ± 420.5 | 15 / 90 | 696.5 ± 56.1 (anchor) | +1,009 |
| 5e-4 | 128 | 1,704.6 ± 215.9 | 10 / 90 | 1,442.1 ± 163.5 | +263 |
| 5e-4 | 256 | 1,732.6 ± 56.0 | 7 / 90 | 631.7 ± 32.3 | +1,101 |

"Flags" counts eval episodes that reached the flag in the last three evals. **No γ 0.99 run reached
the flag there** (0 of 540 episodes). With γ 0.9, 65 of 540 did.

- **γ 0.9 is higher in all 6 configs,** by +263 to +1,101, mean +813. Every γ 0.9 config beats every
  γ 0.99 config except one pair: γ 0.99 lr 5e-4 / 128 (1,442) beats γ 0.9 lr 1e-4 / 256 (1,153).
- **The main setting with only γ changed** (lr 2.5e-4 / 256) goes from 697 to 1,706. This answers
  the open point in the report's discussion: the discount mismatch (DDQN 0.9, PPO 0.99) matters a lot
  for PPO.
- **The best cell is γ 0.9, lr 2.5e-4 / 128: 1,922 ± 180, with 22 / 90 flags.** At 1M it's level
  with PPO at 5M (1,905) and with `s6_ppo_nr` (1,863). It's the best of 12 cells with 3 seeds each,
  so its mean is probably a bit optimistic. The γ effect is large compared to the seed spread, but
  the order among the top γ 0.9 cells (1,705–1,922) isn't settled.
- **In training,** γ 0.9 runs reached the flag 10–1,083 times each, and γ 0.99 runs 3–59 times.
- **Stability:** no run collapsed. The lowest entropy in any update was 0.149 and the largest approx
  KL was 0.048.
- **Time per run:** minibatch 128 takes 28–33 min and minibatch 256 takes 21–27 min.
- **Code:** the six γ 0.99 seed-10 runs are your 11-26 screen (`2ffdcb3`). All the others ran on
  `d52a6a8`.

## The whole set on 1-1 (3 seeds each)
| Run set | Steps | Score | Flags (last 3 evals) |
|---|---|---|---|
| DDQN proposal (`stage2_ddqn`, γ 0.9) | 1M | 1,175.9 ± 91.8 | 0 / 90 |
| DDQN, γ 0.99 grid (6 configs) | 1M | 793–883 | 0 |
| PPO proposal (`stage2_ppo`, γ 0.99, reward 1) | 1M | 637.5 ± 145.2 | 0 / 90 |
| PPO, reward 1/15 (`alt9_ppo_rs15`) | 1M | 793.2 ± 207.7 | 0 / 90 |
| PPO 1/15, γ 0.99, best tuned (lr 5e-4 / 128) | 1M | 1,442.1 ± 163.5 | 0 / 90 |
| **PPO 1/15, γ 0.9, best tuned (lr 2.5e-4 / 128)** | 1M | **1,922.1 ± 179.8** | 22 / 90 |
| PPO + reward normalization (`s6_ppo_nr`, γ 0.99) | 1M | 1,863.2 ± 293.3 | 23 / 90 |
| DDQN (`long5m_ddqn`, γ 0.9) | 5M | 1,707.6 ± 103.0 | 8 / 90 |
| PPO 1/15 (`long5m_ppo_rs15`, γ 0.99) | 5M | 1,904.7 ± 246.1 | 27 / 90 |

The proposal, stage-6 and 5M runs use seeds 0–2. The grid uses seeds 10–12.

## Not tested yet (your call)
- **Transfer:** no γ 0.9 PPO run has been through stage 4 (1-2) yet. Every PPO run so far scored
  below random on 1-2.
- **γ 0.9 combined with reward normalization**, and **γ 0.9 at 5M**.

If you want any of these, send job files. They run when Alon gives the go.

**Files:** `alon/compute/results/to-baruh/2026-11-28_unattended-part4/` (5.9 MB):
- `run-records/` for the 22 new runs (`eval.csv`, `summary.json`, `metrics.csv.gz`,
  `progress.csv.gz`), plus `logs/`;
- `ppo-tuning-grid.csv`: one row for each of the 36 grid runs (score, flags, flags in training,
  commit, wall time, max approx KL, min entropy). The other 14 run records are in the 11-26, part-1
  and part-3 folders.

— Alon
