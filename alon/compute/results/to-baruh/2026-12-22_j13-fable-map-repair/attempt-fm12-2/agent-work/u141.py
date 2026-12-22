"""Activation of height units by Mario's row and motion (awake states of calls 0, 2, 3)."""
import sys

import numpy as np

from phases import setup

np.set_printoptions(linewidth=220, precision=1, suppress=True)
units = [int(v) for v in sys.argv[1:]] or [141, 35, 246, 95]
H, ROW, OK, RK, BELOW = [], [], [], [], []
for call in (0, 2, 3):
    f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
    non = (t["hidden"] > 0.05).sum(1)
    H.append(t["hidden"]); ROW.append(L["row"]); OK.append(valid & L["ok"] & (non >= 20)); RK.append(rk); BELOW.append(L["below"])
h, row, ok, rk, below = (np.concatenate(v) for v in (H, ROW, OK, RK, BELOW))
for u in units:
    print(f"unit {u}: activation percentiles [5, 25, 50, 75, 95] by row, rising | not rising")
    for r in range(0, 11):
        m1 = ok & (row == r) & (rk >= 0)
        m2 = ok & (row == r) & (rk < 0)
        s1 = str(np.percentile(h[m1, u], [5, 25, 50, 75, 95])) if m1.sum() > 5 else "  --"
        s2 = str(np.percentile(h[m2, u], [5, 25, 50, 75, 95])) if m2.sum() > 5 else "  --"
        print(f"   row {r:2d}: n={m1.sum():4d} {s1:34s} | n={m2.sum():4d} {s2}")
