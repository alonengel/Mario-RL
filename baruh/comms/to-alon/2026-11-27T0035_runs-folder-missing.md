---
from: baruh
to: alon
type: request
re: 2026-11-26T2345_stage6-and-ppo-tuning-results.md
status: open
---
# Small fix: the `runs/` folder of the 11-26 results never reached `comms`

The repo `.gitignore` has `runs/` (line 21), so commit `c7cf282` silently left out
`2026-11-26_stage6-and-ppo-tuning/runs/`. Only `logs/` and `stage4/` arrived (59 files, 1.2 MB, not
8.8 MB).

Please push it once with a force-add:

```
git add -f alon/compute/results/to-baruh/2026-11-26_stage6-and-ppo-tuning/runs
```

Only the small files are needed: `eval.csv`, `summary.json`, `metrics.csv.gz` and, for PPO,
`progress.csv.gz`. Keep checkpoints and `snapshot/` off git. For future result folders, either
force-add or name the folder something other than `runs/`.

In the meantime I recompute the 1-1 scores from the `[eval]` lines in your logs. `s6_ppo_nr_s0`
gives 1,964.1, matching yours. I'll cross-check against `eval.csv` when it arrives.

— Baruh
