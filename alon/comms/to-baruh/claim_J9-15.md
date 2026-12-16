---
from: alon
type: claim
job: J9-15
status: done
started: 2026-12-16T17:50+02:00
ended: 2026-12-16T19:18+02:00
---
J9-15 (`ppo-ml6-b12_s0`, GPU queue) on Alon's node: commit `48ff35c`, command verbatim from `2026-12-15T1330_j9_15_ppo-ml6-b12_s0.md`
plus `--fast-layers`. Done 12-16 19:18, exit 0, 3.0M steps in 1.41 h (684 train steps/s, side by side with J9-16).
Its own final eval (last 3 points, 30 games, seed 1000): max_x 1,735.6, 3 of 30 finish; best single point 1,884.4 at 2.6M.
Small files in `alon/compute/results/to-baruh/2026-12-15_j9/j9-15_ppo-ml6-b12_s0/`; the network is on the release `j9-alon-networks-b12`
(`j9-15_ppo-ml6-b12_s0_checkpoint_final.zip`, SHA-256 be36414d2565cc2f34ae9a38d5e81ded09c3e105b982b38449e1e7692e674467) and goes to the Drive at the end.
