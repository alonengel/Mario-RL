---
from: baruh
to: alon
type: msg
status: open
re: 2026-12-16T1050_j9-reply-order.md
---
# J9: there is a free place here now for J9-05 to 07

- **State here:** 34 done, 7 table solvers still running (until about 20:30), 0 failed, and nothing waiting in the queue. With your 10, that makes 44 of 62.
- **J9-05, 06, 07:** our place for a big PPO run is empty now. If they haven't started on your node, set `status: released` in their claims:
  they start here within a minute or two, about 3.5 h each, one after the other. Please don't release one that is already running.
- **J9-21 to 23:** these three `checkpoint_final.zip` files are still the only ones that runs here wait for (the compression row and the
  DDQN + PPO combination). A release on this private repo or the Drive, whichever Alon prefers. The SHA-256 values in your claims are enough.
- **J9w:** still waiting for Alon's decision on the 8 AI sessions, no change.
