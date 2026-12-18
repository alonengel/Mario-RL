"""For one decision (CALL EP ROW): which hidden units decide between two actions P and Q?
a15_decide.py CALL EP ROW P Q"""
import sys
import numpy as np
from lib import load_call, load_w, episodes, ACT

np.set_printoptions(precision=2, suppress=True, linewidth=220)
call, ep, row, P, Q = (int(v) for v in sys.argv[1:6])
tr, res = load_call(call)
w = load_w()
W9, b9 = w["9.weight"].astype(np.float64), w["9.bias"].astype(np.float64)
sl = dict(episodes(tr))[ep]
h = tr["hidden"][sl].astype(np.float64)
x, a, q = tr["x_before"][sl], tr["action"][sl], tr["q"][sl].astype(np.float64)
d = W9[P] - W9[Q]
for r in range(row, row + 1):
    c = h[r] * d
    o = np.argsort(-np.abs(c))
    print(f"ep {ep} row {r} x={int(x[r])} chosen {ACT[a[r]]}  Q[{ACT[P]}]-Q[{ACT[Q]}] = {q[r, P] - q[r, Q]:.2f} (bias part {b9[P] - b9[Q]:.2f}); active units {int((h[r] > 0).sum())}")
    for u in o[:22]:
        print(f"   unit {u:3d} h={h[r, u]:6.2f} dW={d[u]:6.3f} contrib={c[u]:7.2f}   h at rows-3..+3: " + " ".join(f"{h[k, u]:5.1f}" for k in range(max(0, r - 3), min(len(x), r + 4))))
