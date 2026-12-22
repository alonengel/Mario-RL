"""The wasted press before landing in front of the second staircase (x 2311-2320, row 9, A chosen):
is there a unit that is on there and (almost) never when Mario stands or rises? Calls 4, 5, 6."""
import numpy as np

from conv import head
from make6 import build as build6
from phases import setup

np.set_printoptions(linewidth=220, precision=2, suppress=True)
w6 = build6()
A = [2, 4, 5, 7, 9]
N = [0, 1, 3, 6, 8, 10, 11]
HB, HG, HS, HR, HAIR = [], [], [], [], []
for call in (4, 5, 6):
    f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
    q, _ = head(w6, f)
    x, h = t["x_before"], t["hidden"]
    isA = np.isin(q.argmax(1), A)
    non = (h > 0.05).sum(1)
    here = valid & (x >= 2298) & (x <= 2322) & (L["row"] == 9) & ~L["below"]
    HB.append(h[here & isA]); HG.append(h[here & ~isA])
    HS.append(h[valid & stand & (non >= 20)]); HR.append(h[valid & (rk >= 0) & (non >= 20)])
    HAIR.append(h[valid & ~L["below"] & (rk < 0) & (non >= 20)])
hb, hg, hs, hr, hair = (np.concatenate(v) for v in (HB, HG, HS, HR, HAIR))
print(f"bad (A pressed) n={len(hb)}, good (no A) n={len(hg)}, standing n={len(hs)}, rising n={len(hr)}, other air n={len(hair)}")
th = 0.5
on = lambda m: (m > th).mean(0)
score = on(hb) - np.maximum.reduce([on(hs), on(hr)]) * 3
print("unit | on: bad  good  standing  rising  other-air | mean act bad | W8 row (A-actions mean - others mean)")
W8 = w6["8.weight"]
dA = W8[A].mean(0) - W8[N].mean(0)
for u in np.argsort(-score)[:14]:
    print(f"{u:4d} |  {on(hb)[u]:.2f}  {on(hg)[u]:.2f}  {on(hs)[u]:.3f}  {on(hr)[u]:.3f}  {on(hair)[u]:.2f} | {hb[:, u].mean():5.2f} | {dA[u]:+.2f}")
