"""Print raw picture values in a window: python rawpix.py CALLDIR EP K r0 r1 c0 c1"""
import sys

import numpy as np

d, e, k = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
r0, r1, c0, c1 = map(int, sys.argv[4:8])
t = np.load(f"{d}/trace.npz")
i = np.flatnonzero(t["episode"] == e)[k]
p = t["picture"][i]
print("x", t["x_before"][i], "step", t["step"][i])
print("     " + " ".join(f"{c:3d}" for c in range(c0, c1)))
for r in range(r0, r1):
    print(f"{r:3d}: " + " ".join(f"{int(v):3d}" for v in p[r, c0:c1]))
