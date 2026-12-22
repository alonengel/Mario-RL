"""Where are units 506 and 138 on? x histogram of their activity, standing vs moving. Calls 0-6."""
import sys

import numpy as np

from feat import labels
from lib import load

np.set_printoptions(linewidth=220, precision=2, suppress=True)
units = [int(v) for v in sys.argv[1:]] or [506, 138]
H, X, ROW, DX, BELOW = [], [], [], [], []
for call in range(7):
    res, t = load(call)
    L = labels(t)
    x = t["x_before"]
    dx = np.zeros(len(x))
    dx[1:] = x[1:] - x[:-1]
    dx[t["step"] == 0] = 9
    H.append(t["hidden"]); X.append(x); ROW.append(L["row"]); DX.append(dx); BELOW.append(L["below"])
h, x, row, dx, below = (np.concatenate(v) for v in (H, X, ROW, DX, BELOW))
non = (h > 0.05).sum(1)
for u in units:
    a = h[:, u]
    on = a > 1.0
    print(f"unit {u}: on (>1) in {on.mean():.3f} of all decisions; when on: standing still {np.mean(np.abs(dx[on]) <= 1):.2f}, on the floor row 10 {np.mean(row[on] == 10):.2f}, in the air {np.mean(~below[on]):.2f}")
    bins = np.arange(0, 3300, 100)
    hist, _ = np.histogram(x[on], bins)
    tot, _ = np.histogram(x, bins)
    print("   share of decisions with the unit on, by x (hundreds): " + " ".join(f"{int(b // 100)}:{hh / max(tt, 1):.2f}" for b, hh, tt in zip(bins[:-1], hist, tot) if tt > 30 and hh / max(tt, 1) >= 0.05))
    m = on & (np.abs(dx) <= 1) & (row == 10)
    print(f"   standing still on the floor with the unit on: n={m.sum()}  x values: {np.unique((x[m] // 8) * 8)[:40]}  activation pct [10, 50, 90]: {np.percentile(a[m], [10, 50, 90]) if m.any() else None}")
    m2 = on & ~((np.abs(dx) <= 1) & (row == 10))
    print(f"   other decisions with the unit on: n={m2.sum()}  activation pct [10, 50, 90]: {np.percentile(a[m2], [10, 50, 90])}  awake(>=40 on) share {np.mean(non[m2] >= 40):.2f}")
