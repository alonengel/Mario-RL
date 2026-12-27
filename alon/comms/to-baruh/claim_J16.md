---
from: alon
type: claim
job: J16
status: running here
started: 2026-12-27T18:21+02:00
---
J16, J16b and J16c (nine 1M-step runs with 12 buttons) on Alon's node: commit `48ff35c`, the three commands verbatim from
`2026-12-26T1700_j16-ppo-original-settings-12-buttons.md` with seeds 0, 1, 2, plus `--fast-layers` as in our earlier GPU runs.
Order: a short smoke test of the DDQN line, then `ppo-main-b12` s0 + s1, then `ppo-main-b12` s2 next to `ddqn-tuteps-b12` s0-s2, then
`ddqn-g099-b12` s0-s2. Expected end: the PPO runs about 2 hours from the start, everything about 6 hours from the start.
Results will come back on `comms`; the networks go to the Drive folder `checkpoints/2026-12-26_j16-ppo-main-b12/` (Alon uploads by hand).
