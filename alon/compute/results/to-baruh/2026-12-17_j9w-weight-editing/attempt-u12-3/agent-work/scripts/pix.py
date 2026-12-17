"""Print pixel values of a trace picture region: python pix.py CALL EP POS Y0 Y1 X0 X1"""
import sys

import numpy as np

from common import load_trace

call, ep, pos, y0, y1, x0, x1 = map(int, sys.argv[1:8])
t, _ = load_trace(call)
r = np.flatnonzero(t["episode"] == ep)
p = t["picture"][r[pos]].astype(int)
v, c = np.unique(p, return_counts=True)
o = np.argsort(-c)[:15]
print("most common values:", list(zip(v[o].tolist(), c[o].tolist())))
print("    " + " ".join(f"{x:3d}" for x in range(x0, x1)))
for y in range(y0, y1):
    print(f"{y:2d}  " + " ".join(f"{p[y, x]:3d}" for x in range(x0, x1)))
