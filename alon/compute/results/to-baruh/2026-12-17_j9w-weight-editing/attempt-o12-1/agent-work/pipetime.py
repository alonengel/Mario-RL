import numpy as np, sys
sys.path.insert(0, "work")
from common import *
for call in sys.argv[1:]:
    t, r = load_trace(call)
    ep, x, q = t["episode"], t["x_before"], t["q"]
    for name, (lo, hi) in [("pipe1", (430, 437)), ("pipe2", (590, 597)), ("pipe3", (718, 723)), ("pipe4", (893, 899))]:
        m = (x >= lo) & (x <= hi) & (q.max(1) < 10)
        per = np.bincount(ep[m], minlength=30)
        print(call, name, "decisions blocked:", m.sum(), " per-episode (nonzero):", {int(e): int(c) for e, c in enumerate(per) if c})
