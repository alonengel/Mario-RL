"""Forced random actions of every episode inside an x window of a recorded call (to see which games a change that
only acts in that window can touch)."""
import sys
import numpy as np
call, x0, x1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
t = np.load(f"log/calls/{call}/trace.npz")
ep, step, x, act, rnd, pic = (t[k] for k in ("episode", "step", "x_before", "action", "random", "picture"))
for e in range(30):
    idx = np.flatnonzero((ep == e) & (x >= x0) & (x <= x1))
    if not len(idx):
        continue
    r = [(int(step[i]), int(x[i]), int(act[i]), int(np.nonzero(pic[i] == 3)[0].max()) if (pic[i] == 3).any() else -1) for i in idx if rnd[i]]
    if r:
        print(f"ep {e:2d} steps {step[idx[0]]}-{step[idx[-1]]}: random (step, x, action, mario row) {r}")
