import numpy as np, sys
sys.path.insert(0, "work")
from common import *

for call in sys.argv[1:]:
    t, r = load_trace(call)
    ep, x, a, rnd, q = t["episode"], t["x_before"], t["action"], t["random"], t["q"]
    for e in range(30):
        idx = np.flatnonzero((ep == e) & (x >= 900) & (x <= 950))
        if len(idx) == 0:
            continue
        seq = " ".join(f"{x[i]}:{NAMES[a[i]]}{'*' if rnd[i] else ''}(dn-best {q[i, 10] - q[i].max():.1f})" for i in idx[:14])
        print(f"{call} ep {e:2d} max {r['episodes'][e]['max_x']}: {seq}")
    # any x drops (warp)?
    same = np.r_[False, ep[1:] == ep[:-1]]
    drops = np.flatnonzero(same & (np.r_[0, np.diff(x)] < -200))
    print(call, "large x drops:", [(int(ep[i]), int(x[i - 1]), int(x[i])) for i in drops])
