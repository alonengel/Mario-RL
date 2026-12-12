"""Zoomed crop montage: python work/zoom.py CALL EP X0 X1 OUT.png [cols] [r0 r1 c0 c1] [scale]"""
import sys
import numpy as np
sys.path.insert(0, "work")
from png import write_png, montage

call, e, x0, x1, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
cols = int(sys.argv[6]) if len(sys.argv) > 6 else 8
r0, r1, c0, c1 = (int(v) for v in sys.argv[7:11]) if len(sys.argv) > 10 else (30, 84, 15, 75)
scale = int(sys.argv[11]) if len(sys.argv) > 11 else 5
t = np.load(f"log/calls/{call}/trace.npz")
ep, xb, q, act, rnd = t["episode"], t["x_before"], t["q"], t["action"], t["random"]
idx = np.flatnonzero(ep == e)
a = idx[np.argmax(xb[idx] >= x0)]
b = idx[xb[idx] <= x1][-1]
sel = np.arange(a, b + 1)
pics = t["picture"][sel][:, r0:r1, c0:c1]
write_png(out, montage(pics, cols, scale=scale))
d = q[:, 1] - q[:, 0]
print(" ".join(f"{n}:x{xb[i]}/a{act[i]}{'R' if rnd[i] else ''}/{d[i]:.1f}" for n, i in enumerate(sel)))
