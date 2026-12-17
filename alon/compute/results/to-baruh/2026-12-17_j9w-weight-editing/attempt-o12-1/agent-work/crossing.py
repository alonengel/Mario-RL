import numpy as np, sys
sys.path.insert(0, "work")
from common import *
call = sys.argv[1]; X0 = int(sys.argv[2]); before = int(sys.argv[3]) if len(sys.argv) > 3 else 12
t, r = load_trace(call)
ep, x, a, rnd, q = t["episode"], t["x_before"], t["action"], t["random"], t["q"]
for e in range(30):
    idx = np.flatnonzero(ep == e)
    cross = idx[x[idx] >= X0]
    if len(cross) == 0: continue
    c = cross[0]
    seq = idx[(idx >= c - before) & (idx <= c + 3)]
    print(f"ep {e:2d}: " + " ".join(f"{x[i]}:{NAMES[a[i]]}{'*' if rnd[i] else ''}({q[i].max():.0f})" for i in seq))
