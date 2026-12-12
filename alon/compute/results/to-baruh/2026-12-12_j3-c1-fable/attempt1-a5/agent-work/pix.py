"""Dump raw pixel values of a crop for a few decisions: python work/pix.py CALL ROWIDX r0 r1 c0 c1"""
import sys
import numpy as np
call, i = sys.argv[1], int(sys.argv[2])
r0, r1, c0, c1 = (int(v) for v in sys.argv[3:7])
t = np.load(f"log/calls/{call}/trace.npz")
p = t["picture"][i]
print("x", t["x_before"][i], "act", t["action"][i], "mode value", np.bincount(p.ravel()).argmax())
print("     " + " ".join(f"{c:3d}" for c in range(c0, c1)))
for r in range(r0, r1):
    print(f"{r:3d}: " + " ".join(f"{v:3d}" for v in p[r, c0:c1]))
