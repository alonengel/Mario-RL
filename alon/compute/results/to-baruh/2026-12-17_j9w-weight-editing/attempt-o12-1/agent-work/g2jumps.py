import numpy as np, sys
sys.path.insert(0, "work")
from common import *
from goomba import goomba_cols
HOLD = np.array([0,0,1,0,1,1,0,1,0,1,0,0], bool)
for call in sys.argv[3:]:
    t, r = load_trace(call)
    ep, x, a, rnd = t["episode"], t["x_before"], t["action"], t["random"]
    lo, hi = int(sys.argv[1]), int(sys.argv[2])
    for e in range(30):
        idx = np.flatnonzero((ep == e) & (x >= lo) & (x < hi))
        if len(idx) == 0: continue
        mx, end = r["episodes"][e]["max_x"], r["episodes"][e]["end"]
        out = []
        for i in idx:
            g = goomba_cols(t["picture"][i])
            press = (i > 0 and ep[i - 1] == e and not HOLD[a[i - 1]] and HOLD[a[i]])
            out.append(f"{x[i]}{'^' if press else ''}:{NAMES[a[i]]}{'*' if rnd[i] else ''}{g if g else ''}")
        print(f"{call} ep{e:2d} max={mx:4d} {end[:4]}: " + " ".join(out[:14]))
