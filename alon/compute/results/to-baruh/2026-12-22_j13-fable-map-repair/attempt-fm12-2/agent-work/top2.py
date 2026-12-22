"""Top step of the second staircase: the decision in which Mario arrives (came down a row) against the
decisions in which he already stands there. Which units tell them apart? Calls 0, 2, 3, 4, 5."""
import numpy as np

from conv import head
from make5 import build as build5
from phases import setup

np.set_printoptions(linewidth=220, precision=2, suppress=True)
w5 = build5()
A = [2, 4, 5, 7, 9]
N = [0, 1, 3, 6, 8, 10, 11]
HA, HS, MA, MS, XA, XS = [], [], [], [], [], []
for call in (0, 2, 3, 4, 5):
    f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
    q, _ = head(w5, f)
    x, h = t["x_before"], t["hidden"]
    mA = q[:, A].max(1) - q[:, N].max(1)
    arr = valid & (x >= 2400) & (x <= 2447) & (L["row"] == 6) & (L["drow"] > 0)
    std = valid & (x >= 2405) & (x <= 2447) & (L["row"] == 6) & (L["drow"] == 0) & L["below"]
    HA.append(h[arr]); HS.append(h[std]); MA.append(mA[arr]); MS.append(mA[std]); XA.append(x[arr]); XS.append(x[std])
ha, hs, ma, ms, xa, xs = (np.concatenate(v) for v in (HA, HS, MA, MS, XA, XS))
print(f"arrival decisions n={len(ha)} (A-margin of step 5: {np.percentile(ma, [10, 50, 90])}), standing decisions n={len(hs)} (A-margin {np.percentile(ms, [10, 50, 90])})")
print("arrival x:", np.sort(xa))
late = xa >= 2418   # the harmful ones: he arrives late, the press is wasted
print("late arrivals (x >= 2418):", late.sum(), " A-margin:", ma[late])
th = 0.5
on_l, on_e, on_s = (ha[late] > th).mean(0), (ha[~late] > th).mean(0), (hs > th).mean(0)
score = on_l - on_s
print("unit | on: late arrival  early arrival  standing | mean act late / standing")
for u in np.argsort(-score)[:14]:
    print(f"{u:4d} |  {on_l[u]:.2f}  {on_e[u]:.2f}  {on_s[u]:.2f} | {ha[late, u].mean():5.2f} {hs[:, u].mean():5.2f}")
