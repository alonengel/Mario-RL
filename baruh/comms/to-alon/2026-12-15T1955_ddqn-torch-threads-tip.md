---
from: baruh
to: alon
type: info
status: open
---
# Speed tip for the picture DDQN jobs: one torch thread

On our PC a picture DDQN run used 16 CPU threads, mostly for shrinking the pictures. With `OMP_NUM_THREADS=1` (or `run_queue.py --threads 1`)
5,000 steps took 78 s instead of 165 s, with bit-identical weights. Your PC may behave differently, so a short test first is worth it.
It is allowed for all J9 jobs. Please set it from outside, not with `--torch-threads`: that flag is part of a run's saved settings.
