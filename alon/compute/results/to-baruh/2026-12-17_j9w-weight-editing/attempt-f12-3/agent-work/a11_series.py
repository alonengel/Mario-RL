"""Full Q vector time series for part of an episode: a11 CALL EP START COUNT"""
import sys
import numpy as np
from lib import load_call, episodes, ACT

call, ep, start, count = (int(v) for v in sys.argv[1:5])
tr, res = load_call(call)
sl = dict(episodes(tr))[ep]
h = tr["hidden"][sl].astype(np.float64)
x, a, rnd, q = tr["x_before"][sl], tr["action"][sl], tr["random"][sl], tr["q"][sl].astype(np.float64)
nact = (h > 0).sum(1)
print("                              " + " ".join(f"{s:>6s}" for s in ACT) + "   h349  h322  h463  h335")
for i in range(max(0, start), min(len(x), start + count)):
    d = q[i] - q[i].max()
    print(f"{i:4d} x={int(x[i]):4d} {ACT[a[i]]:6s}{'*' if rnd[i] else ' '} n={nact[i]:2d} Qmax={q[i].max():7.2f} " + " ".join(f"{v:6.2f}" for v in d)
          + f"  {h[i,349]:5.1f} {h[i,322]:5.1f} {h[i,463]:5.1f} {h[i,335]:5.1f}")
