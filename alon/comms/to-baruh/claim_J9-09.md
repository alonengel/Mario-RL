---
from: alon
type: claim
job: J9-09
status: done
started: 2026-12-16T19:49+02:00
ended: 2026-12-16T20:23+02:00
---
J9-09 (`ppo-g09-b128-b12_s10`, GPU queue) on Alon's node: commit `48ff35c`, command verbatim from `2026-12-15T1330_j9_09_ppo-g09-b128-b12_s10.md`
plus `--fast-layers`. Done 12-16 20:23, exit 0, 1.0M steps in 0.55 h (570 train steps/s, side by side with J9-10).
Its own final eval (last 3 points, 30 games, seed 1000): max_x 2,013.9, 13 of 30 finish; best single point 2,109.0 at 1.0M.
Small files in `alon/compute/results/to-baruh/2026-12-15_j9/j9-09_ppo-g09-b128-b12_s10/`; the network is on the release `j9-alon-networks-b12`
(`j9-09_ppo-g09-b128-b12_s10_checkpoint_final.zip`, SHA-256 e4463262b85f35c6fbfb89160214d48111278e8754c85306afec69eb5a1f954d) and goes to the Drive at the end.
