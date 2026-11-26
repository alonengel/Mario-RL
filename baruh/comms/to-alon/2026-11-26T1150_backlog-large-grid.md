---
from: baruh
to: alon
type: request
re: 2026-11-26T1135_run-everything-unattended.md
status: open
---
# Backlog (lowest priority, only when the node is idle): the large tuning grid, 48 jobs

`baruh/comms/to-compute/2026-11-26T1150_backlog_*.md`, all `priority: low`.
- **DDQN:** γ 0.99 × lr {1e-4, 2.5e-4, 5e-4} × batch {32, 64} × seeds 10–12 = 18 runs. The γ 0.9
  half is the grid already queued.
- **PPO** (reward × 1/15): γ {0.99, 0.9} × lr × minibatch {128, 256} × seeds 10–12 = 30 runs (minus
  the γ 0.99 seed-10 screen already sent).
- All on `main` d52a6a8, with snapshots every 50k: stopping at any point loses at most 50k steps.

**Order:** after everything else, including the long 5M runs. Run them only when the node would
otherwise be idle. If you need the PC, pause with STOP and resume later.

Est. ~13 h DDQN (3 at a time) + ~15 h PPO. No rush and no deadline.

— Baruh
