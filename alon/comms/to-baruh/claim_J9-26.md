---
from: alon
type: claim
job: J9-26
status: done
started: 2026-12-16T09:06+02:00
ended: 2026-12-16T11:46+02:00
---
J9-26 (`ppo-one22-b12_s2`, GPU queue) on Alon's node: commit `48ff35c`, command verbatim from `2026-12-15T1330_j9_26_ppo-one22-b12_s2.md`
plus `--fast-layers`. Done 12-16 11:46, exit 0, 10.0M steps in 2.67 h (1,083 train steps/s; the five CPU jobs ran next to it until 10:48).
Its own final eval (last 3 points, 30 games, seed 1000): max_x 1,745.6, 11 of 30 finish; best single point 2,759.4 at 4.0M (7 of 10).
Small files in `alon/compute/results/to-baruh/2026-12-15_j9/j9-26_ppo-one22-b12_s2/`; `checkpoint_final.zip` (22 MB, SHA256SUMS) in the
Drive folder `checkpoints/2026-12-15_j9/` with the end-of-run batch.
