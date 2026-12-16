---
from: alon
type: claim
job: J9-17
status: done
started: 2026-12-16T12:13+02:00
ended: 2026-12-16T13:28+02:00
---
J9-17 (`ppo-ml6-b12_s2`, GPU queue) on Alon's node: commit `48ff35c`, command verbatim from `2026-12-15T1330_j9_17_ppo-ml6-b12_s2.md`
plus `--fast-layers`. Done 12-16 13:28, exit 0, 3.0M steps in 1.24 h (805 train steps/s; next to J9-21 until 12:39).
Its own final eval (last 3 points, 30 games, seed 1000): max_x 2,465.5, 8 of 30 finish; best single point 2,631.2 at 2.4M.
Small files in `alon/compute/results/to-baruh/2026-12-15_j9/j9-17_ppo-ml6-b12_s2/`; `checkpoint_final.zip` (21 MB, SHA256SUMS) in the
Drive folder `checkpoints/2026-12-15_j9/` with the end-of-run batch.
