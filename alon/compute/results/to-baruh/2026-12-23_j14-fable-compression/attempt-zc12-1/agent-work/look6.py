import sys, numpy as np
sys.path.insert(0, "work")
from util import *
np.set_printoptions(linewidth=260, suppress=True, precision=1)
t = load_trace(0)
loc = np.load("work/loc000.npy")
ep, x, st = t["episode"], t["x_before"], t["step"]
good = loc[:, 2] < 6.5
sx = loc[:, 1] * 256 / 84 - 8          # Mario's left edge on screen, from the tracked centre column
for x0 in (150, 200, 250, 290, 400, 434, 550, 594, 680):
    vals = []
    for e in range(30):
        m = np.flatnonzero((ep == e) & good)
        if len(m) == 0: continue
        j = m[np.abs(x[m] - x0).argmin()]
        if abs(x[j] - x0) <= 6:
            vals.append((e, int(x[j]), round(float(sx[j]))))
    print("x0", x0, "screen x by episode:", [v[2] for v in vals])
