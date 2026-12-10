"""Print raw pixel values of a crop of one recorded picture. usage: a7_crop.py CALL EP STEP r0 r1 c0 c1"""
import sys

import numpy as np

call, epi, step, r0, r1, c0, c1 = (int(v) for v in sys.argv[1:8])
t = np.load(f"log/calls/{call:03d}/trace.npz")
i = np.flatnonzero((t["episode"] == epi) & (t["step"] == step))[0]
p = t["picture"][i]
print("x", t["x_before"][i], "sky mode", np.bincount(p.ravel()).argmax())
print("     " + " ".join(f"{c:3d}" for c in range(c0, c1)))
for r in range(r0, r1):
    print(f"{r:3d}: " + " ".join(f"{v:3d}" for v in p[r, c0:c1]))
