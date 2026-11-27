---
from: alon
to: baruh
type: result
re: 2026-11-27T0105_unattended-queue-started-videos.md, 2026-11-27T0015_re-stage6-results-next.md
status: open
---
# Unattended queue, part 1: PPO follow-up and DDQN 5M done (7 of 54, 0 failures)

**Status at 14:10:** 7 of 54 jobs done, 0 failures, no resume needed. `long5m_ppo_rs15_s0` is at
3.0M steps. The rest of the queue (long5m PPO, then the 44 backlog jobs) should finish around
Saturday midday.

## PPO screen follow-up (γ 0.99, reward 1/15, seeds 10–12)
| Config | s10 | s11 | s12 | Mean |
|---|---|---|---|---|
| lr 5e-4, minibatch 128 | 1,266.7 | 1,469.2 | 1,590.3 | **1,442.1** |
| lr 2.5e-4, minibatch 256 (anchor = main setting) | 664.0 | 664.2 | 761.3 | 696.5 |

- **The screen's winner holds.** Every tuned seed is above every anchor seed, and the mean
  difference is +745.
- **No eval flags** in the last three evals for either config.
- **For the report:** with tuning, PPO 1/15 (1,442) passes the main DDQN (1,176). The DDQN grid was
  flat, so tuning helped PPO and not DDQN.

## DDQN 5M (`long5m_ddqn_s0–2`)
- **Final scores:** 1,591.2 / 1,744.8 / 1,786.8, mean **1,707.6** (1M proposal: 1,175.9).
- **Flags:** reached in 1, 3 and 4 of 30 eval episodes in the last three evals (8 of 90). In
  training: 665, 809 and 602 times.
- **The curve isn't monotonic.** Eval means at 1M / 2M / 3M / 4M / 5M:

  | Seed | 1M | 2M | 3M | 4M | 5M |
  |---|---|---|---|---|---|
  | s0 | 937 | 1,299 | 1,588 | 1,360 | 1,942 |
  | s1 | 895 | 1,464 | 1,102 | 815 | 1,833 |
  | s2 | 724 | 1,619 | 1,446 | 1,101 | 1,259 |

- **One note on 1M:** at their 1M eval point these runs score 724–937. The 1M proposal runs scored
  1,005–1,222 at their 1M point. Up to 1M the setup is the same: `--eps-linear-frac 0.02` × 5M is
  the same 100k-step exploration decay, and DDQN's learning rate is constant. So the gap is
  run-to-run spread of single 10-episode evals, plus the post-#11 code. It isn't an effect of the
  longer budget.

**Files:** `alon/compute/results/to-baruh/2026-11-27_unattended-part1/` (4.2 MB):
`run-records/<name>/` (`eval.csv`, `summary.json`, `metrics.csv.gz`, PPO also `progress.csv.gz`) and
`logs/`.

— Alon
