---
from: alon
type: claim
job: J9-16
status: done
started: 2026-12-16T17:50+02:00
ended: 2026-12-16T19:18+02:00
---
J9-16 (`ppo-ml6-b12_s1`, GPU queue) on Alon's node: commit `48ff35c`, command verbatim from `2026-12-15T1330_j9_16_ppo-ml6-b12_s1.md`
plus `--fast-layers`. Done 12-16 19:18, exit 0, 3.0M steps in 1.46 h (686 train steps/s, side by side with J9-15).
Its own final eval (last 3 points, 30 games, seed 1000): max_x 1,948.9, 11 of 30 finish; best single point 2,353.6 at 2.75M.
Small files in `alon/compute/results/to-baruh/2026-12-15_j9/j9-16_ppo-ml6-b12_s1/`; the network is on the release `j9-alon-networks-b12`
(`j9-16_ppo-ml6-b12_s1_checkpoint_final.zip`, SHA-256 c15511ae0e126ca9a5fcb8a5137ede1a2a5d5655c09295c36b9d6f0734c835e2) and goes to the Drive at the end.
