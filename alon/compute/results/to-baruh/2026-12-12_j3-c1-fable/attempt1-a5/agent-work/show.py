"""Montage of pictures: python work/show.py CALL EP X0 X1 OUT.png [cols] [stride]"""
import sys
import numpy as np
sys.path.insert(0, "work")
from png import write_png, montage

call, e, x0, x1, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
cols = int(sys.argv[6]) if len(sys.argv) > 6 else 8
stride = int(sys.argv[7]) if len(sys.argv) > 7 else 1
t = np.load(f"log/calls/{call}/trace.npz")
ep, xb, q, act, rnd = t["episode"], t["x_before"], t["q"], t["action"], t["random"]
idx = np.flatnonzero(ep == e)
# window by position in episode (x can stall), first index with x>=x0 to last index with x<=x1
a = idx[np.argmax(xb[idx] >= x0)]
bcand = idx[xb[idx] <= x1]
b = bcand[-1]
sel = np.arange(a, b + 1)[::stride]
pics = t["picture"][sel]
write_png(out, montage(pics, cols))
d = q[:, 1] - q[:, 0]
for n, i in enumerate(sel):
    print(n, "x", xb[i], "act", act[i], "R" if rnd[i] else "", "dq", round(float(d[i]), 2))
