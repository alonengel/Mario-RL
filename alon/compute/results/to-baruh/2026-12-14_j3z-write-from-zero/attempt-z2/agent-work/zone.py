"""Print the decisions of chosen episodes inside an x range. usage: zone.py CALL x0 x1 ep [ep ...]"""
import sys
import numpy as np
call, x0, x1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
eps = [int(a) for a in sys.argv[4:]]
t = np.load(f"log/calls/{call}/trace.npz")
ep, step, x, act, rnd, pic, hid = (t[k] for k in ("episode", "step", "x_before", "action", "random", "picture", "hidden"))
try:
    units = np.load(f"work/units_{call}.npy", allow_pickle=True)
except OSError:
    units = None
for e in eps:
    print("=== episode", e)
    for i in np.flatnonzero((ep == e) & (x >= x0) & (x <= x1)):
        p = pic[i]
        ys, xs = np.nonzero(p == 3)
        m = (int(ys.max()), int(xs[ys.argmax()])) if len(ys) else None
        en = [(int(a), int(b)) for a, b in zip(*np.nonzero(p == 2))]
        fired = "" if units is None else " ".join(f"{units[u][0]}@{units[u][1]},{units[u][2]}" for u in np.flatnonzero(hid[i] > 0))
        col = ""
        if m:  # height of the solid column under/ahead of Mario: top solid row in cols c-1..c+4
            tops = []
            for cc in range(m[1] - 1, min(16, m[1] + 5)):
                s = np.nonzero(p[:, cc] == 1)[0]
                tops.append(str(int(s.min())) if len(s) else "--")
            col = "tops[c-1..c+4] " + " ".join(tops)
        print(f"st {step[i]:4d} x {x[i]:4d} a {act[i]}{'R' if rnd[i] else ' '} mario {m} {col} en {en} {fired}")
