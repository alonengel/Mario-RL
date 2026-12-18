import numpy as np, sys
sys.path.insert(0, "work")
from feat import head
t = np.load("log/calls/000/trace.npz"); w = dict(np.load("base.npz"))
X = np.load("work/X_000.npy")
ep = t["episode"]; st = t["step"]; x = t["x_before"]; a = t["action"]
q, h, pre = head(w, X)
e, s0, s1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
m = np.flatnonzero((ep == e) & (st >= s0) & (st <= s1))
live = np.flatnonzero((h > 0).mean(0) > 0)
# show units whose activation varies notably in this window
var = h[m][:, live].max(0) - h[m][:, live].min(0)
sel = live[var > 4.0]
W9 = w["9.weight"]
print("units:", " ".join(f"{u:5d}" for u in sel))
print("W9mean", " ".join(f"{W9[:, u].mean():5.2f}" for u in sel))
for i in m:
    print(f"{st[i]:3d} x{x[i]:4d} a{a[i]:2d} Q{q[i].max():6.1f} | " + " ".join(f"{h[i, u]:5.1f}" for u in sel))
