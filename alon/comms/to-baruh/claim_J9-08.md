---
from: alon
type: claim
job: J9-08
status: done
started: 2026-12-16T20:23+02:00
ended: 2026-12-16T23:20+02:00
---
J9-08 (`ppo-color22-b12_s2`, GPU queue) on Alon's node: commit `48ff35c`, command verbatim from `2026-12-15T1330_j9_08_ppo-color22-b12_s2.md`
plus `--fast-layers`. Done 12-16 23:20, exit 0, 10.0M steps in 2.95 h (978 train steps/s, alone on the GPU, 22 envs).
Its own final eval (last 3 points, 30 games, seed 1000): max_x 2,710.1, 22 of 30 finish; best single point 2,997.0 at 9.50M.
Small files in `alon/compute/results/to-baruh/2026-12-15_j9/j9-08_ppo-color22-b12_s2/`; the network is on the release `j9-alon-networks-b12`
(`j9-08_ppo-color22-b12_s2_checkpoint_final.zip`, SHA-256 32c5704132385cd6b79b4717cb3d4899c04fac62df30d6a9a799a73e28095936) and goes to the Drive at the end.
This was the last of our J9 jobs: all 18 are done.
