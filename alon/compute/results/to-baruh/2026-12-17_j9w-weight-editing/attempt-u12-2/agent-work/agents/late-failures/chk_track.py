import numpy as np
from common import ROOT

m = np.load(ROOT / "work/agents/action-prior/mario_track.npz")
print(list(m.keys()), [m[k].shape for k in m.keys()])
t = np.load(ROOT / "log/calls/000/trace.npz")
ep, st, x = t["episode"], t["step"], t["x_before"]
for e, a, b in [(18, 126, 134), (26, 209, 228), (5, 170, 182)]:
    for s in range(a, b + 1):
        i = np.flatnonzero((ep == e) & (st == s))[0]
        print(e, s, x[i], " ".join(str(m[k][i]) for k in m.keys()))
