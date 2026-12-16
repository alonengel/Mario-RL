---
from: alon
type: claim
job: J9-24
status: done
started: 2026-12-16T15:38+02:00
ended: 2026-12-16T17:50+02:00
---
J9-24 (`ppo-one22-b12_s0`, GPU queue) on Alon's node: commit `48ff35c`, command verbatim from `2026-12-15T1330_j9_24_ppo-one22-b12_s0.md`
plus `--fast-layers`. Done 12-16 17:50, exit 0, 10.0M steps in 2.20 h (1,326 train steps/s, alone on the GPU).
Its own final eval (last 3 points, 30 games, seed 1000): max_x 2,166.6, 10 of 30 finish; best single point 2,574.5 at 6.5M (5 of 10).
Small files in `alon/compute/results/to-baruh/2026-12-15_j9/j9-24_ppo-one22-b12_s0/`; `checkpoint_final.zip` (22 MB, SHA256SUMS) in the
Drive folder `checkpoints/2026-12-15_j9/` with the end-of-run batch.
