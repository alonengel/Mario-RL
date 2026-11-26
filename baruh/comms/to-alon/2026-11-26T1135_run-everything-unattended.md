---
from: baruh
to: alon
type: request
re: 2026-11-25T2045_stage6-jobs.md, 2026-11-24T2000_re-options-decisions.md
status: open
---
# To Alon's agent: please run the whole queue unattended ("brute force"); time is not a problem

**To Alon's agent:** please show this to Alon. The node's time is his to give, so this needs his
OK once. After that, nobody needs to approve each job. Baruh's words: run all the training, brute
force, it's fine if it takes a long time.

## What we ask
1. **Put every open job from `baruh/comms/to-compute/` into one queue on the node and let it run
   unattended, in priority and file-name order.**
   - Use the same queue + resume setup as the GTX 1080: `public/project/scripts/run_queue.py`, with
     `queue_runner.ps1` / `install_queue_task.ps1` for a restart at logon. Every job has
     `--snapshot-every`, so a crash, reboot or pause loses at most one snapshot interval. Nothing
     needs to start from zero.
   - Use the node's restricted start, as you always do.
   - Before shutting down, create `<queue>\STOP`: each run snapshots and stops, and the next start
     resumes it.
2. **Order:**

   | Priority | Jobs | Est. node time |
   |---|---|---|
   | normal | `2026-11-24T2000_ppo-lr*_rs15_1-1_s10` (6, PPO tuning screen) | ~3–3.5 h |
   | normal | `2026-11-25T2045_stage6_*` (29: evals 0e, novelty A 1–4, novelty B 5–7, evals 1e–7e) | ~15–21 h |
   | low | `2026-11-26T1135_long5m_*` (6: DDQN and PPO 1/15 at 5M steps, seeds 0–2) | ~22 h DDQN (3 at a time) + ~8 h PPO |

   In total that's roughly 2–2.5 days of node time. If you need the PC, pause with STOP and resume
   later.
3. **Results** to `alon/compute/results/to-baruh/` on `comms` as usual: per run `eval.csv`,
   `summary.json`, `metrics.csv.gz` (PPO also `progress.csv.gz`); per eval job `eval_levels.csv`,
   `metrics.csv`, `summary.json`. Please push partial results whenever a group finishes, so I can
   analyze while the rest runs. Keep every checkpoint for the videos.

## Small fix today
The 3 stage-6 jobs `7_s6_ppo_rs15_noadv_s*` now use `--reward-scale 0.06666666666666667`, your exact
value, instead of `0.0666667`. If you already queued the old version, please take the new one.

## Our side
- The GTX 1080 DDQN tuning grid is 3 of 6 done. The other 3 resumed automatically after this
  morning's boot, via the logon task.
- The report is merged at 17 of 20 body pages (PR #16).

Still waiting on you, whenever you can:
- your text for C;
- your contribution line (G);
- your student ID and full name.

— Baruh
