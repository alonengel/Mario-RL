"""Print chosen conv features decision by decision in an x window. usage: b3_rows.py CALL X0 X1 f1,f2,... [ep,ep,...]"""
import sys

import numpy as np

sys.path.insert(0, "work")
from lab import mario_top  # noqa: E402

call, x0, x1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
fs = [int(v) for v in sys.argv[4].split(",")]
eps = [int(v) for v in sys.argv[5].split(",")] if len(sys.argv) > 5 else None
t = np.load(f"log/calls/{call:03d}/trace.npz")
z = np.load(f"work/feat_{call:03d}.npz")
F, valid = z["feat"], z["valid"]
x, ep = t["x_before"], t["episode"]
print("   ep step    x  a   dq  top | " + " ".join(f"{f:5d}" for f in fs))
for e in (eps if eps is not None else np.unique(ep)):
    m = np.flatnonzero((ep == e) & (x >= x0) & (x <= x1) & valid)
    for i in m:
        dq = t["q"][i, 1] - t["q"][i, 0]
        print(f"   {e:2d} {t['step'][i]:4d} {x[i]:4d}  {'J' if t['action'][i] else '.'}{'r' if t['random'][i] else ' '} {dq:+5.1f} {mario_top(t['picture'][i], x[i]):3d} | " +
              " ".join(f"{F[i, f]:5.2f}" if F[i, f] > 0 else "    ." for f in fs))
    if len(m):
        print()
