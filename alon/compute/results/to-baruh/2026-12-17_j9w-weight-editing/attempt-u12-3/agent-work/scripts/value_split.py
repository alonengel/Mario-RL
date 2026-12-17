"""How well does the common component of W9 (mean over actions) read out the value level?
python value_split.py CALL [WEIGHTS]"""
import sys

import numpy as np

from common import NAMES, ROOT, load_trace, load_weights

call = int(sys.argv[1])
w = load_weights(sys.argv[2] if len(sys.argv) > 2 else ROOT / "base.npz")
t, res = load_trace(call)
h = t["hidden"].astype(np.float32)
W9, b9 = w["9.weight"], w["9.bias"]
m = W9.mean(0)
v = h @ m
q = t["q"]
qmax = q.max(1)
print("check: mean Q == v + mean b9 ? max err %.4f" % np.abs(q.mean(1) - (v + b9.mean())).max())
print("v percentiles:", np.percentile(v, [1, 5, 10, 25, 50, 75, 90, 95, 99]).round(2))
for lo, hi in [(-100, 0), (0, 5), (5, 20), (20, 50), (50, 80), (80, 200)]:
    s = (qmax > lo) & (qmax <= hi)
    print(f"Qmax in ({lo},{hi}] n={s.sum():5d}  v: min {v[s].min() if s.any() else 0:7.2f} med {np.median(v[s]) if s.any() else 0:7.2f} max {v[s].max() if s.any() else 0:7.2f}")
# per-action spread of Q relative to max, in low vs high states
low, high = qmax <= 5, qmax > 50
for name, s in (("low (Qmax<=5)", low), ("high (Qmax>50)", high)):
    d = q[s] - qmax[s, None]
    print(name, "n=%d" % s.sum(), "median Q[a]-Qmax per action:", {NAMES[a]: round(float(np.median(d[:, a])), 2) for a in range(12)})
# hidden activity statistics
act = (h > 0)
print("\nhidden units never active:", int((act.sum(0) == 0).sum()), " active <1% of decisions:", int((act.mean(0) < 0.01).sum()))
print("mean #active units per decision: %.1f" % act.sum(1).mean())
