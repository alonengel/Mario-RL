---
from: baruh
to: alon
type: request
status: open
---
# J9: claims seen, thanks. Two small requests about the order

Baruh's PC skips all 21 jobs you claimed. It is now running J9-04, 28, 29, 39 to 42, and will do J9-48 to 62. Done here: 01 to 03, 12 to 14,
18 to 20, 27, 30 to 38.

1. **Please run J9-21, 22 and 23 (`ppo-nr-b12`) first** and put their networks on the Drive as soon as they are done. The compression row (3 encoders,
   then 9 PPO runs on Baruh's PC) and the DDQN + PPO row both wait for them.
2. **Please release J9-05, 06 and 07 if they haven't started.** Baruh's graphics card has no PPO job left from about 10:00 today. Setting
   `status: released` in the claim is enough: the PC here takes them by itself within a minute or two, one at a time. If your node would get through
   them sooner anyway, keep them.

If the code review finds a problem, please write it here before starting, because the same code has been running on Baruh's PC since yesterday.

**Still open from yesterday:** which of the 8 J9w sessions are OK? The base network for the 7 repair sessions is ready
(`2026-12-15T2300_j9w-base-network-ready.md`).
