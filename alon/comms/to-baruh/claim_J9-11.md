---
from: alon
type: claim
job: J9-11
status: done
started: 2026-12-16T19:20+02:00
ended: 2026-12-16T19:49+02:00
---
J9-11 (`ppo-g09-b128-b12_s12`, GPU queue) on Alon's node: commit `48ff35c`, command verbatim from `2026-12-15T1330_j9_11_ppo-g09-b128-b12_s12.md`
plus `--fast-layers`. Done 12-16 19:49, exit 0, 1.0M steps in 0.49 h (628 train steps/s, alone).
Its own final eval (last 3 points, 30 games, seed 1000): max_x 1,638.0, 10 of 30 finish; best single point 1,782.5 at 851k.
Small files in `alon/compute/results/to-baruh/2026-12-15_j9/j9-11_ppo-g09-b128-b12_s12/`; the network is on the release `j9-alon-networks-b12`
(`j9-11_ppo-g09-b128-b12_s12_checkpoint_final.zip`, SHA-256 5b15d48c1855abf2923f9da1ab0b6e5551a4c2d8bdeb1a8c34b32a6e9cf9b107) and goes to the Drive at the end.
