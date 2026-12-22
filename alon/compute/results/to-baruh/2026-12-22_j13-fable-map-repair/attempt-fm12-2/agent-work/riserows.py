"""Rising states by Mario's row: are they covered by the chosen 'rising' units? Which other units could cover the gaps?"""
import sys

import numpy as np

from lib import load
from phases import setup

np.set_printoptions(linewidth=220, precision=2, suppress=True)
f, valid, L, since, rk, stand, prel, prel2, t = setup(0)
h = t["hidden"]
non = (h > 0.05).sum(1)
ok = valid & L["ok"] & (non >= 20)
row, col = L["row"], L["col"]
units = [int(v) for v in sys.argv[1:]] or [277, 289, 254, 503, 469, 402, 318, 113]
S = h[:, units].sum(1)
rise = ok & (rk >= 0)
notrise = ok & (rk < 0)
fallair = ok & (since >= 1) & ~L["below"]
print("units", units)
print("row: n rising | covered (sum>3) | per-unit on-rate")
for r in range(1, 11):
    m = rise & (row == r)
    if m.sum() < 5:
        continue
    print(f" row {r:2d}: n={m.sum():4d} covered {np.mean(S[m] > 3):.2f} | " + " ".join(f"{u}:{np.mean(h[m, u] > 0.5):.2f}" for u in units))
print("by column:")
for c in range(3, 10):
    m = rise & (col == c)
    if m.sum() >= 5:
        print(f" col {c}: n={m.sum():4d} covered {np.mean(S[m] > 3):.2f}")
# uncovered rising states: which units are on there but seldom when not rising?
unc = rise & (S <= 3)
print("uncovered rising states:", unc.sum(), "rows", np.bincount(row[unc], minlength=11), "cols", np.bincount(col[unc], minlength=10))
on_unc = (h[unc] > 0.5).mean(0)
on_fall = (h[fallair] > 0.5).mean(0)
on_stand = (h[ok & stand] > 0.5).mean(0)
score = on_unc - np.maximum(on_fall, on_stand)
print("candidates for the gaps: unit on(uncovered rising) on(falling in air) on(standing) mean act in uncovered")
for u in np.argsort(-score)[:15]:
    print(f"   {u:4d} {on_unc[u]:.2f} {on_fall[u]:.2f} {on_stand[u]:.2f}  {h[unc, u].mean():.2f}")
