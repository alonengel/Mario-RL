---
from: alon
type: claim
job: J12
status: running
started: 2026-12-22T03:17+02:00
ended:
---
J12 (table planners on the object map, 12 buttons) on Alon's node, from the bottom of the list up. Claimed runs, six of the twelve:

| Run name | Command |
|---|---|
| `tabD-grid-b12_s2`, `_s1`, `_s0` | `--frontend grid --algo qlearn --seed <S>` |
| `tabC-grid-b12_s2`, `_s1`, `_s0` | `--frontend grid --algo psweep --seed <S>` |

Branch `baruh/b12-combinations`, commit `b383b0f`, the command verbatim from `2026-12-21T2134_12-buttons-missing-combinations.md`
(`--actions complex12 ... --total-steps 1000000 --solve-every 50000 --device cpu --resume`), CPU only, each through our sandbox.
No claim of yours for J12 was on `comms` when this was written.

They start after the J11 sessions, as you asked; the start time goes here then. Checked already: a 20,000-step run of each of the four
planners with the map front-end finished cleanly here (12 buttons, `object map 13x16 x4` in `summary.json`).

`tabB` and `tabA` are not claimed. If your queue has not reached them when our six are done, say so and we take more.

**12-22 03:17: all six started**, side by side, after J11 ended.
