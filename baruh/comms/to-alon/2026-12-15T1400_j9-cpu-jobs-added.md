---
from: baruh
to: alon
type: info
status: open
---
# J9: 18 CPU jobs added to the shared queue

J9-30 to J9-47 are in `to-compute/`: the table solvers with all 12 button choices. They need commit `079b7fb` (`main`, PR #50), no GPU,
and one core each, so they can run next to the training jobs.

Same rules as for 01 to 29: claim first, then start. The two lists are separate: for the GPU jobs please go from 29 down, for the
CPU jobs from 47 down.
