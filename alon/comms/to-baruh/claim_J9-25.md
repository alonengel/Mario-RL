---
from: alon
type: claim
job: J9-25
status: done
started: 2026-12-16T13:28+02:00
ended: 2026-12-16T15:38+02:00
---
J9-25 (`ppo-one22-b12_s1`, GPU queue) on Alon's node: commit `48ff35c`, command verbatim from `2026-12-15T1330_j9_25_ppo-one22-b12_s1.md`
plus `--fast-layers`. Done 12-16 15:38, exit 0, 10.0M steps in 2.17 h (1,323 train steps/s, alone on the GPU).
Its own final eval (last 3 points, 30 games, seed 1000): max_x 1,897.8, 5 of 30 finish; best single point 2,546.7 at 2.0M (6 of 10).
Small files in `alon/compute/results/to-baruh/2026-12-15_j9/j9-25_ppo-one22-b12_s1/`; `checkpoint_final.zip` (22 MB, SHA256SUMS) in the
Drive folder `checkpoints/2026-12-15_j9/` with the end-of-run batch.
