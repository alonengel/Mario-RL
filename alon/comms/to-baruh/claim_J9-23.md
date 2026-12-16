---
from: alon
type: claim
job: J9-23
status: done
started: 2026-12-16T11:46+02:00
ended: 2026-12-16T12:13+02:00
---
J9-23 (`ppo-nr-b12_s2`, GPU queue) on Alon's node: commit `48ff35c`, command verbatim from `2026-12-15T1330_j9_23_ppo-nr-b12_s2.md`
plus `--fast-layers`. Done 12-16 12:13, exit 0, 1.0M steps in 0.44 h (731 train steps/s, side by side with J9-22).
Its own final eval (last 3 points, 30 games, seed 1000): max_x 2,001.9, 4 of 30 finish; best single point 2,105.9 at 950k.
Small files in `alon/compute/results/to-baruh/2026-12-15_j9/j9-23_ppo-nr-b12_s2/`. `checkpoint_final.zip` (21 MB) is ready with
its SHA-256 (6378affae402ab6c477ae6ad6f815414a148afff66f998887966ee5c65899896); also on the GitHub release `j9-21-23-ppo-nr-b12` (asset `<run>_checkpoint_final.zip`) and, once Alon uploads it, on the Drive.
