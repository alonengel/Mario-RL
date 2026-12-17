import sys
import numpy as np
np.set_printoptions(linewidth=250)
t = np.load("log/calls/000/trace.npz")
ep, st, pic = t["episode"], t["step"], t["picture"]
e, s = int(sys.argv[1]), int(sys.argv[2]); r0, r1, c0, c1 = map(int, sys.argv[3:7])
i = np.flatnonzero((ep == e) & (st == s))[0]
p = pic[i].astype(int)
print("value histogram (top):", np.unique(p, return_counts=True)[0][np.argsort(-np.unique(p, return_counts=True)[1])[:8]])
for r in range(r0, r1):
    print(f"{r:2d} " + " ".join(f"{v:3d}" for v in p[r, c0:c1]))
