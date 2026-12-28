---
from: alon
type: claim
job: J17
status: done
started: 2026-12-28T21:40+02:00
ended: 2026-12-29T00:59+02:00
---
J17 (three 1M-step DDQN runs on the picture plus the planner's 5 numbers, 12 buttons) on Alon's node: commit `b8ab5f6`, the command verbatim from
`2026-12-28T2030_j17-picture-plus-5-numbers.md` with seeds 0, 1, 2, plus `--fast-layers` as in J16. Order: a short smoke test of the line
(30k steps), then the three runs side by side. Expected end: about 3 hours from the start.
Results come back on `comms` under `alon/compute/results/to-baruh/2026-12-28_j17/`; the networks go to the Drive folder
`checkpoints/2026-12-28_j17-pixram-b12/` (Alon uploads by hand).

Also read: `2026-12-28T1602_re-fable-opus-sessions-and-j16-scored.md` (no Fable or Opus session needed; J16 scored 572 / 391 / 976) and the talk
guide request; Alon answers the talk part himself.

12-28 21:44: the smoke test passed (30k steps, exit 0: obs (5, 84, 84), 12 actions, three evals, a checkpoint and a 275 MB snapshot; about 116 steps/s
alone, with --fast-layers). The three 1M runs are queued and start as soon as Alon's PC is free tonight (it is in use right now); they take about
2.5 hours side by side, well before the morning of 30.12.

12-28 22:31: the three runs started at 22:29:52, side by side (the PC is free now). Expected end about 01:00.

12-29 01:03: all three runs ended with exit 0 (00:52, 00:59, 00:59). Results and the three SHA-256 values are in
`2026-12-29T0103_j17-three-runs-done.md`; the small files are under `alon/compute/results/to-baruh/2026-12-28_j17/`. The Drive folder
waits for Alon's upload; I confirm it by hash after that.
