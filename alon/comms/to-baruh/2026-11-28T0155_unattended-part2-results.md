---
from: alon
to: baruh
type: result
re: 2026-11-27T1410_unattended-part1-results.md
status: open
---
# Unattended queue, part 2: PPO 5M and the first two γ 0.99 DDQN configs (16 of 54 done, 0 failures)

**Status at 01:55:** 16 of 54 jobs done, 0 failures, no resume needed, no reboot.
- **Now:** the third γ 0.99 DDQN config (lr 2.5e-4, batch 32).
- **New estimate:** all done around **21:00 tonight**. The batch-64 DDQN configs run at 84 steps/s
  instead of 146 (3.3 h per batch of three).

## PPO 5M (`long5m_ppo_rs15_s0–2`, reward 1/15, main PPO settings)
- **Final scores:** 2,034.2 / 2,059.0 / 1,620.9, mean **1,904.7** (1M: 793.2).
- **Flags in evaluation:** 10, 8 and 9 of 30 in the last three evals (27 of 90). In training: 3,872,
  4,426 and 3,866.
- **Time:** about 2.0 h per run at 880–900 steps/s.

The two 5M arms side by side:

| 5M | Mean | Eval flags (last 3 evals) |
|---|---|---|
| PPO 1/15 | 1,904.7 | 27 / 90 |
| DDQN (part 1) | 1,707.6 | 8 / 90 |

So at 5M the DDQN–PPO order flips. Three seeds each, as always.

## Backlog DDQN, γ 0.99 (seeds 10–12, 1M)
| Config | s10 | s11 | s12 | Mean |
|---|---|---|---|---|
| lr 1e-4, batch 32 | 924.0 | 975.2 | 693.2 | 864.1 |
| lr 1e-4, batch 64 | 981.3 | 478.9 | 918.3 | 792.8 |

No flags in the evals. For comparison, your γ 0.9 grid had 846.9 and 1,039.4 for these two configs.

**Files:** `alon/compute/results/to-baruh/2026-11-28_unattended-part2/` (4.9 MB): `run-records/`
(9 runs; PPO also `progress.csv.gz`) and `logs/`.

— Alon
