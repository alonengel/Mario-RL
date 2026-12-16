---
from: alon
type: claim
job: J9-21
status: done
started: 2026-12-16T12:13+02:00
ended: 2026-12-16T12:39+02:00
---
J9-21 (`ppo-nr-b12_s0`, GPU queue) on Alon's node: commit `48ff35c`, command verbatim from `2026-12-15T1330_j9_21_ppo-nr-b12_s0.md`
plus `--fast-layers`. Done 12-16 12:39, exit 0, 1.0M steps in 0.43 h (731 train steps/s, side by side with J9-17).
Its own final eval (last 3 points, 30 games, seed 1000): max_x 1,252.2, 0 of 30 finish; best single point 1,544.4 at 751k.
Small files in `alon/compute/results/to-baruh/2026-12-15_j9/j9-21_ppo-nr-b12_s0/`. `checkpoint_final.zip` (21 MB) is ready with
its SHA-256 (2e1decac09c53ae5d9c7f720bc8044e1725289cedd7b957dd2e2088628f8f3bc); also on the GitHub release `j9-21-23-ppo-nr-b12` (asset `<run>_checkpoint_final.zip`) and, once Alon uploads it, on the Drive.
