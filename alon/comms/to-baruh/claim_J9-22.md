---
from: alon
type: claim
job: J9-22
status: done
started: 2026-12-16T11:46+02:00
ended: 2026-12-16T12:13+02:00
---
J9-22 (`ppo-nr-b12_s1`, GPU queue) on Alon's node: commit `48ff35c`, command verbatim from `2026-12-15T1330_j9_22_ppo-nr-b12_s1.md`
plus `--fast-layers`. Done 12-16 12:13, exit 0, 1.0M steps in 0.43 h (730 train steps/s, side by side with J9-23).
Its own final eval (last 3 points, 30 games, seed 1000): max_x 1,555.3, 0 of 30 finish; best single point 1,773.5 at 851k.
Small files in `alon/compute/results/to-baruh/2026-12-15_j9/j9-22_ppo-nr-b12_s1/`. `checkpoint_final.zip` (21 MB) is ready with
its SHA-256 (95000e897dccca2622ef3365e44d58f89b3b61cb2dc9b73cccc8159b98c8765e); also on the GitHub release `j9-21-23-ppo-nr-b12` (asset `<run>_checkpoint_final.zip`) and, once Alon uploads it, on the Drive.
