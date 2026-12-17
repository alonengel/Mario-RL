import numpy as np, sys
sys.path.insert(0, "work")
from common import *
call = sys.argv[1]; lo, hi = int(sys.argv[2]), int(sys.argv[3]); dlo, dhi = int(sys.argv[4]), int(sys.argv[5])
t, r = load_trace(call)
ep, x, a, rnd, q = t["episode"], t["x_before"], t["action"], t["random"], t["q"]
for e in range(30):
    idx = np.flatnonzero(ep == e)
    # first entry into [lo, hi) after last time below lo (one pass)
    sel = idx[(x[idx] >= lo) & (x[idx] < hi)]
    if len(sel) == 0: continue
    mx = r["episodes"][e]["max_x"]; end = r["episodes"][e]["end"]
    tag = "DIED" if (dlo <= mx <= dhi and end == "died") else ("TL" if end == "time_limit" and mx <= dhi else "pass")
    print(f"{call} ep {e:2d} {tag:4s} max={mx:4d}: " + " ".join(f"{x[i]}:{NAMES[a[i]]}{'*' if rnd[i] else ''}({q[i].max():.0f})" for i in sel[:16]))
