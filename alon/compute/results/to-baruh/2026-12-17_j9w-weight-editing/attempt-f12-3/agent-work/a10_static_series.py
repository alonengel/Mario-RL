"""Time series of the few active units during a static stretch: a10 CALL EP START COUNT"""
import sys
import numpy as np
from lib import load_call, episodes, ACT

np.set_printoptions(precision=2, suppress=True, linewidth=250)
call, ep, start, count = (int(v) for v in sys.argv[1:5])
tr, res = load_call(call)
sl = dict(episodes(tr))[ep]
h = tr["hidden"][sl].astype(np.float64)
x, a, rnd, q, pic = tr["x_before"][sl], tr["action"][sl], tr["random"][sl], tr["q"][sl].astype(np.float64), tr["picture"][sl]
units = [148, 446, 349, 322, 137, 367, 432, 463, 379, 244, 129, 335]
print("units", units)
for i in range(start, start + count):
    d = np.abs(pic[i].astype(int) - pic[i - 1].astype(int))
    ys, xs = np.nonzero(d > 8)
    box = f"diff px {len(ys):3d} rows {ys.min()}-{ys.max()} cols {xs.min()}-{xs.max()}" if len(ys) else "no diff"
    print(f"{i:4d} x={int(x[i]):4d} {ACT[a[i]]:6s}{'*' if rnd[i] else ' '} h:", " ".join(f"{v:5.1f}" for v in h[i, units]),
          "| Q-Qmax R+A %.2f R %.2f R+B %.2f A %.2f L+A+B %.2f up %.2f |" % tuple(q[i, k] - q[i].max() for k in (2, 1, 3, 5, 9, 11)), box)
