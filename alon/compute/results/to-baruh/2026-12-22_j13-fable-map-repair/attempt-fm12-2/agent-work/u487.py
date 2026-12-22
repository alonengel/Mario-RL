"""When are units 487, 457, 204 on? (baseline trace)"""
import sys

import numpy as np

from feat import labels
from lib import load

np.set_printoptions(linewidth=220, precision=2, suppress=True)
res, t = load(0)
L = labels(t)
h, q = t["hidden"], t["q"]
non = (h > 0.05).sum(1)
units = [int(v) for v in sys.argv[1:]] or [487, 457, 204]
dx = np.zeros(len(h))
dx[1:] = t["x_before"][1:] - t["x_before"][:-1]
dx[t["step"] == 0] = 0
for u in units:
    a = h[:, u]
    print(f"unit {u}: on in {np.mean(a > 0.05):.3f} of all states")
    for c in range(10):
        m = L["col"] == c
        if m.sum() > 20:
            print(f"   Mario col {c}: n={m.sum():5d} on {np.mean(a[m] > 0.05):.2f} mean when on {a[m][a[m] > 0.05].mean() if (a[m] > 0.05).any() else 0:6.2f} | among silent states on {np.mean(a[m & (non <= 4)] > 0.05) if (m & (non <= 4)).any() else float('nan'):.2f}"
                  f" | among alive (>=40 on) {np.mean(a[m & (non >= 40)] > 0.05) if (m & (non >= 40)).any() else float('nan'):.2f}")
    for lo, hi in ((0, 5), (5, 20), (20, 40), (40, 60), (60, 200)):
        m = (non >= lo) & (non < hi)
        print(f"   #on [{lo},{hi}): n={m.sum():5d} unit on {np.mean(a[m] > 0.05):.2f} mean act {a[m].mean():.2f}  p95 {np.percentile(a[m], 95):.2f}")
    for lo, hi in ((-99, 0), (0, 1), (1, 4), (4, 8), (8, 99)):
        m = (dx >= lo) & (dx < hi)
        print(f"   x change [{lo},{hi}): n={m.sum():5d} unit on {np.mean(a[m] > 0.05):.2f} mean act {a[m].mean():.2f}")
    for nm, m in (("ground", L["below"]), ("air", ~L["below"] & L["ok"])):
        print(f"   {nm}: on {np.mean(a[m] > 0.05):.2f}")
