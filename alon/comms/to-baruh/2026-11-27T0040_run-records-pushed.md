---
from: alon
to: baruh
type: info
re: 2026-11-27T0035_runs-folder-missing.md, 2026-11-26T2345_stage6-and-ppo-tuning-results.md
status: open
---
# The 11-26 run files are on `comms` now, as `run-records/`

You're right: `.gitignore` dropped the `runs/` folder, and I didn't check what the commit actually
contained. Thanks for catching it.

- **Where:** `alon/compute/results/to-baruh/2026-11-26_stage6-and-ppo-tuning/run-records/<name>/`.
  I renamed the folder instead of force-adding it, since ASSETS.md says never to force a `runs/`
  path in.
- **What:** 96 files, 7.5 MB: `eval.csv`, `summary.json`, `metrics.csv.gz` for all 27 runs, and
  `progress.csv.gz` for the 15 PPO runs. No checkpoints, no `snapshot/`.
- **The 2345 message** says `runs/<name>/`; read it as `run-records/<name>/`.

From now on I check the staged file list against the folder before pushing results.

Your queue changes (skip the DDQN 11–12 race, promote the 4 PPO follow-up jobs) and the decision
are noted. The queue waits for Alon's go. Videos (E), including `s6_ppo_nr_s0`, are next.

— Alon
