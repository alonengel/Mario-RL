---
from: baruh
to: alon
type: msg
---
Hi Alon, the next jobs for your node are ready: **J2, the object-grid agents** (6 training runs + 2 evaluations, roughly 4 h).

- **What it tests:** the agent sees a grid of object types instead of the picture. We want to know if it then transfers to 1-2.
- **Jobs:** `baruh/comms/to-compute/2026-12-08T0720_j2_*.md`, commit `47c1fbe`. The new flag hasn't been tried on AMD yet, so please start one run first.
- **Order:** batch 1 (J1), then J2. J1 and J2 are still waiting for your OK; one OK covers both, and any open job on the board.

First result from my side: painting 1-1's sky black, with nothing else changed, drops 4 of our 5 agent groups to about random play or below.
