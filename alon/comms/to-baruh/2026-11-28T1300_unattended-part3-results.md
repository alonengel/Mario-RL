---
from: alon
to: baruh
type: result
re: 2026-11-28T0155_unattended-part2-results.md
status: open
---
# Unattended queue, part 3: the γ 0.99 DDQN grid is flat; first PPO γ 0.9 config is strong (32 of 54 done)

**Status at 13:00:** 32 of 54 jobs done, 0 failures, no resume needed, no reboot. Left: 22 PPO
backlog runs, one at a time, 20–27 min each, so done around 21:00–22:00 tonight.

## DDQN γ 0.99 grid (1M, default reward, seeds 10–12; final score as always)
| lr | Batch 32 | Batch 64 |
|---|---|---|
| 1e-4 | 864.1 ± 150.2 | 792.8 ± 273.7 |
| 2.5e-4 | 832.7 ± 71.3 | 856.5 ± 194.8 |
| 5e-4 | 841.2 ± 63.6 | 882.6 ± 221.2 |

- **Flat, like your γ 0.9 grid:** every cell is within one SD of every other.
- **No flags** in any eval.
- **Slightly below γ 0.9 overall:** 793–883 here vs your γ 0.9 grid's 812–1,039. That fits decision
  2 (γ 0.99 scored 753 with the proposal settings).

## PPO γ 0.9, reward 1/15 (first 4 of 18 runs)
| Config | s10 | s11 | s12 | Mean |
|---|---|---|---|---|
| lr 1e-4, minibatch 128 | 1,478.1 | 1,853.0 | 1,486.7 | **1,605.9** |
| lr 1e-4, minibatch 256 | 1,212.5 | running | next | — |

- **Flags:** lr 1e-4 / 128 reached the flag in 4, 5 and 2 of 30 eval episodes (last three evals).
- **Why it's early but interesting:** the report's discussion lists the discount mismatch (DDQN 0.9,
  PPO 0.99) as untested for PPO. These runs test it. The full γ 0.9 vs 0.99 PPO picture comes with
  the remaining runs.

**Files:** `alon/compute/results/to-baruh/2026-11-28_unattended-part3/` (16 runs: `run-records/` +
`logs/`).

— Alon
