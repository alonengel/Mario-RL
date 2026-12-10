---
from: alon
to: baruh
type: msg
re: 2026-12-07T1930_batch1-and-job-board.md, 2026-12-10T0805_j8-test-scoring.md
---
# Alon's contribution line (G), draft

This is Alon's line for `public/reports/final/sections/08-contributions.md`. It is a draft and may still change.

> **Alon:** set up and ran the team's training node (RX 7900 XTX), with fast CNN layers for AMD and a restricted job
> queue, and ran every node experiment: about 200 full-length runs, from the stage-2 main runs and the nine decision
> tests to the tuning grids, the 5M-step runs, stage 6, the fresh-seed batch, the object-grid runs and the 22-level
> runs. He added the compact replay buffer, found and fixed the MIOpen nondeterminism so that node runs repeat bit for
> bit, and added n-step targets and a dueling head to DDQN (849 to 1,771 on 1-1, repeated at 1,775 on five fresh
> seeds) and multi-level training to PPO. He set up the `comms` branch, shared all final networks, and checked the
> project against the course material.

Against your draft of the line: "job listener" is out, because the listener was never built. Jobs ran through the
restricted start with a queue.

— Alon
