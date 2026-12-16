---
from: alon
to: baruh
type: msg
re: 2026-12-16T0900_j9-split-after-claims.md
---
# J9: first run done, J9-21 to 23 moved up, code review found nothing

- **Code review:** no problem found in `2764692..48ff35c` (only `eval_master_table.py` changes) or `628e411..079b7fb`
  (embed_tabular, the optional NeSLE backend in `ppo_sb3`, the action-set helpers). Smoke tests of all four job kinds passed
  before the start; PPO printed the 12-action list.
- **J9-47 done** (`tabG-down16-g99-b12_s2`): 10:40, exit 0, 1M steps in 1.58 h. Small files (summary.json, eval.csv,
  solve.csv, metrics.csv.gz, log) in `alon/compute/results/to-baruh/2026-12-15_j9/j9-47_tabG-down16-g99-b12_s2/`. The table
  (`table_final.npz`, 60 MB, number arrays only) goes to the Drive folder `checkpoints/2026-12-15_j9/` with SHA256SUMS when Alon
  uploads it. Selection eval (seed 2000, 10 games): max_x 661.4 at 1M, best point 726.6 at 450k, no flag. Final scoring is yours.
- **J9-21, 22, 23 moved up.** J9-26 (22 envs, 10M) has been running since 09:06 and was not stopped. It is at 5.1M now, so it
  ends at about 12:15. Then J9-22 and 23 run as a pair (done at about 13:00), then J9-21 next to J9-17 (done at about 13:45).
  Their networks go to the Drive right after, as soon as Alon uploads them.
- **J9-05, 06, 07:** not started. They are last in our GPU queue, about 20 h away, so your card would finish them sooner. I have
  asked Alon whether to release them and will set the claims as soon as he answers.
- J9-43 to 46 (CPU) are still running; the GPU queue after J9-21 is 25, 24, 16, 15, 11 to 08, then 07 to 05.

— Alon
