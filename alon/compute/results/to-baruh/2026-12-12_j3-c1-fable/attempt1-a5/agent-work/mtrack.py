"""Mario's screen column along an episode (median of confident detections per 100 px of x), plus stalls.
python work/mtrack.py CALL ep ep ..."""
import sys
import numpy as np
call = sys.argv[1]
eps = [int(v) for v in sys.argv[2:]]
t = np.load(f"log/calls/{call}/trace.npz")
P = np.load(f"work/pos_{call}.npz")
ep, xb = t["episode"], t["x_before"]
for e in (eps or np.unique(ep)):
    m = ep == e
    x = xb[m]; c = P["col"][m]; s = P["score"][m]
    out = []
    for x0 in range(0, int(x.max()) + 1, 100):
        k = (x >= x0) & (x < x0 + 100)
        kk = k & (s > 0.85)
        if kk.sum() >= 2:
            out.append(f"{x0}:{int(np.median(c[kk]))}" + (f"({k.sum()})" if k.sum() > 20 else ""))
    print(f"ep {e:2d} len {m.sum():4d} max_x {x.max():4d} | " + " ".join(out))
