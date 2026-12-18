"""Print the decisions of every episode inside an x range: a3_range.py CALL X0 X1 [maxrows]"""
import sys
import numpy as np
from lib import load_call, episodes, ACT

call, x0, x1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
maxrows = int(sys.argv[4]) if len(sys.argv) > 4 else 60
tr, res = load_call(call)
x, a, rnd, q = tr["x_before"], tr["action"], tr["random"], tr["q"]
for (ep, sl), r in zip(episodes(tr), res["episodes"]):
    xs, as_, rn = x[sl], a[sl], rnd[sl]
    m = np.flatnonzero((xs >= x0) & (xs <= x1))
    if len(m) == 0:
        continue
    m = m[:maxrows]
    s = " ".join(f"{int(xs[i])}:{ACT[as_[i]]}{'*' if rn[i] else ''}" for i in m)
    print(f"ep {ep:2d} max_x {r['max_x']:4d} {r['end'][:4]} n={len(m)}: {s}")
