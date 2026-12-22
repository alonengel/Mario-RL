"""How many hidden units are on in a state, and what does that depend on? (baseline trace)"""
import numpy as np

from feat import labels
from lib import load

np.set_printoptions(linewidth=220, precision=2, suppress=True)
res, t = load(0)
L = labels(t)
h, q = t["hidden"], t["q"]
non = (h > 0.05).sum(1)
tot = h.sum(1)
print("number of units on: percentiles [1,5,25,50,75,95,99]", np.percentile(non, [1, 5, 25, 50, 75, 95, 99]))
print("histogram of #on (bins of 10):", np.bincount(non // 10))
qmax, spread = q.max(1), q.max(1) - q.min(1)
for lo, hi in ((0, 5), (5, 20), (20, 40), (40, 60), (60, 80), (80, 100), (100, 200)):
    m = (non >= lo) & (non < hi)
    if m.sum():
        print(f"#on in [{lo},{hi}): n={m.sum():5d} qmax median {np.median(qmax[m]):7.2f} [{np.percentile(qmax[m], 5):.1f},{np.percentile(qmax[m], 95):.1f}]  spread median {np.median(spread[m]):.2f}"
              f"  Mario col hist {np.bincount(np.clip(L['col'][m], 0, 15), minlength=10)[:10]}  mean x {t['x_before'][m].mean():.0f}")
print("by Mario column: median #on, median qmax")
for c in range(0, 10):
    m = L["col"] == c
    if m.sum() > 10:
        print(f"  col {c}: n={m.sum():5d} #on median {np.median(non[m]):5.0f}  qmax median {np.median(qmax[m]):7.2f}")
