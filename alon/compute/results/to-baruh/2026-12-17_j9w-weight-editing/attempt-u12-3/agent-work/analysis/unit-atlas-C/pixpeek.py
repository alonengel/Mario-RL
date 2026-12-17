"""Print pixel values of a picture region: python pixpeek.py EP POS Y0 Y1 X0 X1"""
import sys

import numpy as np

from alib import load_trace

ep, pos, y0, y1, x0, x1 = map(int, sys.argv[1:7])
t, _ = load_trace(0)
r = np.flatnonzero(t["episode"] == ep)
i = r[pos]
p = t["picture"][i].astype(int)
print("row", i, "x_before", t["x_before"][i], "action", t["action"][i])
v, c = np.unique(p, return_counts=True)
o = np.argsort(-c)[:12]
print("most common:", list(zip(v[o].tolist(), c[o].tolist())))
print("    " + " ".join(f"{x:3d}" for x in range(x0, x1)))
for y in range(y0, y1):
    print(f"{y:2d}  " + " ".join(f"{p[y, x]:3d}" for x in range(x0, x1)))
