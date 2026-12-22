"""Pre-landing states split by enemy distance: on-rate of candidate units, and how often A is pressed."""
import sys

import numpy as np

from lib import load
from phases import setup

np.set_printoptions(linewidth=220, precision=2, suppress=True)
call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
h, q = t["hidden"], t["q"]
non = (h > 0.05).sum(1)
ok = valid & L["ok"]
units = [316, 401, 125, 50, 463, 441, 287, 162, 492]
pre = ok & (prel | prel2)
a = q.argmax(1)
isA = np.isin(a, [2, 4, 5, 7, 9])
mA = q[:, [2, 4, 5, 7, 9]].max(1) - q[:, [0, 1, 3, 6, 8, 10, 11]].max(1)
# enemy anywhere within 5 columns to the right, in the rows from Mario down to the floor
pic = t["picture"]
n = len(h)
near = np.zeros(n, bool)
for i in range(n):
    r, c = L["row"][i], L["col"][i]
    if r < 0:
        continue
    near[i] = (pic[i][max(r - 1, 0):11, c + 1:c + 6] == 2).any()
for name, m in (("pre-landing, enemy within 5 cols ahead", pre & near), ("pre-landing, no enemy ahead", pre & ~near)):
    print(f"{name}: n={m.sum()}  A chosen {isA[m].mean():.2f}  A-margin pct[10,25,50,75,90] {np.percentile(mA[m], [10, 25, 50, 75, 90])}  #on median {np.median(non[m]):.0f}  qmax median {np.median(q[m].max(1)):.0f}")
    print("    on-rate: " + " ".join(f"{u}:{np.mean(h[m, u] > 0.5):.2f}" for u in units))
