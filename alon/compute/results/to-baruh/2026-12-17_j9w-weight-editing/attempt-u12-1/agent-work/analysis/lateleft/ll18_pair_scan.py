"""Goomba pair after pit 2: rows of calls 0-3 at x in [XLO, XHI) with Mario at ground level (feet 70-74), the last
decisions before the pair. For every live unit: max pre-activation over all rows outside [1440, 1560) (all calls), and
the values on the target rows; units with target values above the outside max are listed.
Usage: python work/analysis/lateleft/ll18_pair_scan.py [XLO=1480] [XHI=1525]"""
import sys
import numpy as np
from lllib import load, NAMES

XLO = float(sys.argv[1]) if len(sys.argv) > 1 else 1480
XHI = float(sys.argv[2]) if len(sys.argv) > 2 else 1525
P, X, T, info = [], [], [], []
for call in (0, 1, 2, 3):
    d = load(call)
    rows = d["rows"]
    x = d["tr"]["x_before"][rows]
    feet = d["z"]["mario_row_bottom"][rows]
    t = (x >= XLO) & (x < XHI) & (feet >= 70) & (feet <= 74)
    P.append(d["pre"])
    X.append(x)
    T.append(t)
    for p in np.flatnonzero(t):
        i = rows[p]
        q = d["q2"][p]
        info.append((call, int(d["tr"]["episode"][i]), int(d["tr"]["step"][i]), int(x[p]), NAMES[int(np.argmax(q))],
                     q[[2, 4, 5, 7, 9]].max() - q[[0, 1, 3, 6, 8, 10, 11]].max(), d["res"]["episodes"][int(d["tr"]["episode"][i])]["max_x"]))
P, X, T = np.concatenate(P), np.concatenate(X), np.concatenate(T)
out = (X < 1440) | (X >= 1560)
live = np.flatnonzero((P > 0).mean(0) > 0.001)
omax = P[out].max(0)
print(f"target rows: {int(T.sum())}")
for k, t in enumerate(info):
    print(f"  {k:2d} c{t[0]} e{t[1]} s{t[2]} x {t[3]} s2-greedy {t[4]} a_pref {t[5]:.2f} game max {t[6]}")
cov = (P[T][:, live] > omax[live][None, :]).sum(0)
order = np.argsort(-cov)
print(f"{'unit':>4s} {'outmax':>7s} {'cover':>5s} | target values")
for j in order[:12]:
    u = live[j]
    if cov[j] == 0:
        break
    print(f"{u:4d} {omax[u]:7.1f} {cov[j]:5d} | " + " ".join(f"{v:.0f}" for v in P[T, u]))
