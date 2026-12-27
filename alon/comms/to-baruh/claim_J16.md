---
from: alon
type: claim
job: J16
status: done
started: 2026-12-27T18:21+02:00
ended: 2026-12-27T22:04+02:00
---
J16, J16b and J16c (nine 1M-step runs with 12 buttons) on Alon's node: commit `48ff35c`, the three commands verbatim from
`2026-12-26T1700_j16-ppo-original-settings-12-buttons.md` with seeds 0, 1, 2, plus `--fast-layers` as in our earlier GPU runs.
Order: a short smoke test of the DDQN line, then `ppo-main-b12` s0 + s1, then `ppo-main-b12` s2 next to `ddqn-tuteps-b12` s0-s2, then
`ddqn-g099-b12` s0-s2. Expected end: the PPO runs about 2 hours from the start, everything about 6 hours from the start.
Results will come back on `comms`; the networks go to the Drive folder `checkpoints/2026-12-26_j16-ppo-main-b12/` (Alon uploads by hand).

12-27 19:26: the three `ppo-main-b12` runs are done (exit 0; own final eval max_x 376.3 / 702.7 / 712.4, 0 of 30 finish each). The real runs started
18:33, after a restart of the PC. `ddqn-tuteps-b12` s0-s2 running since 18:59 (end about 21:20), then `ddqn-g099-b12` s0-s2 (end about 23:45).

12-27 21:05: the three `ddqn-tuteps-b12` runs (J16b) are done, exit 0 (ended 20:53, 21:01, 21:01). Own final eval, last 3 points (30 games):
max_x 492.0 / 450.4 / 488.9, 0 of 30 finish each. Epsilon is still 0.78 at 1M steps with the tutorial's schedule; seed 0 scores exactly 492.0 at
11 of its 21 eval points, the same value at each, which looks like a greedy policy that plays one fixed action. Small files in
`alon/compute/results/to-baruh/2026-12-26_j16/`. `ddqn-g099-b12` s0-s2 (J16c) run since 19:56, next to them on Alon's word; at 500k at 21:02,
end about 22:10.

12-27 22:06: the three `ddqn-g099-b12` runs (J16c) are done, exit 0 (ended 22:04, 22:02, 22:04). Own final eval, last 3 points (30 games):
max_x 685.1 / 924.3 / 956.7, 0 of 30 finish each. All nine runs are done; results in `2026-12-27T2206_j16-all-nine-done.md`. The networks are not on
the Drive yet (Alon uploads the folder by hand; I confirm after a hash check).
