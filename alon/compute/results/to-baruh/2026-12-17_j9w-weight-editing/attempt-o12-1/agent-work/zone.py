import numpy as np, sys
sys.path.insert(0, "work")
from common import *
call = sys.argv[1]; lo, hi = int(sys.argv[2]), int(sys.argv[3])
t, r = load_trace(call)
ep, x, a, rnd, q = t["episode"], t["x_before"], t["action"], t["random"], t["q"]
for e in range(30):
    idx = np.flatnonzero((ep == e) & (x >= lo) & (x < hi))
    if len(idx) == 0: continue
    died = r["episodes"][e]["max_x"] < hi + 5
    print(f"ep {e:2d} {'DIED' if died else 'ok  '}: " + " ".join(f"{x[i]}:{NAMES[a[i]]}{'*' if rnd[i] else ''}({q[i].max():.0f})" for i in idx[:22]))
