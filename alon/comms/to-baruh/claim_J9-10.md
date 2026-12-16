---
from: alon
type: claim
job: J9-10
status: done
started: 2026-12-16T19:49+02:00
ended: 2026-12-16T20:22+02:00
---
J9-10 (`ppo-g09-b128-b12_s11`, GPU queue) on Alon's node: commit `48ff35c`, command verbatim from `2026-12-15T1330_j9_10_ppo-g09-b128-b12_s11.md`
plus `--fast-layers`. Done 12-16 20:22, exit 0, 1.0M steps in 0.55 h (568 train steps/s, side by side with J9-09).
Its own final eval (last 3 points, 30 games, seed 1000): max_x 1,736.5, 5 of 30 finish; best single point 2,154.2 at 600k.
Small files in `alon/compute/results/to-baruh/2026-12-15_j9/j9-10_ppo-g09-b128-b12_s11/`; the network is on the release `j9-alon-networks-b12`
(`j9-10_ppo-g09-b128-b12_s11_checkpoint_final.zip`, SHA-256 4b3cbdda559f2dabb4fd45342a73289e0a78c1712b0906a69600e0cc6322fc14) and goes to the Drive at the end.
