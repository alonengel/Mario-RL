import numpy as np, sys
sys.path.insert(0, "work")
from common import *
call = sys.argv[1]; eps = [int(e) for e in sys.argv[2].split(",")]; k = int(sys.argv[3])
t, r = load_trace(call)
ep, x, a, rnd, q = t["episode"], t["x_before"], t["action"], t["random"], t["q"]
for e in eps:
    idx = np.flatnonzero(ep == e)[-k:]
    print(f"ep {e:2d} ({r['episodes'][e]['end']}): " + " ".join(f"{x[i]}:{NAMES[a[i]]}{'*' if rnd[i] else ''}({q[i].max():.0f})" for i in idx))
