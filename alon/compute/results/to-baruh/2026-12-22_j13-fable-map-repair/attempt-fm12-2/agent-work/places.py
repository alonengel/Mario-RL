"""Which units are on at one place and off at others? Places = x range and Mario row (from a trace).
python work/places.py CALL"""
import sys

import numpy as np

from lib import load
from phases import setup

np.set_printoptions(linewidth=220, precision=2, suppress=True)
call = int(sys.argv[1]) if len(sys.argv) > 1 else 2
f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
w = dict(np.load("base.npz"))
W8 = w["8.weight"]
h, x = t["hidden"], t["x_before"]
row = L["row"]
ok = valid & L["ok"]
places = {
    "pipe4 top (x 905-950, row 6)": ok & (x >= 905) & (x <= 950) & (row == 6),
    "pipe3 top (x 728-775, row 6)": ok & (x >= 728) & (x <= 775) & (row == 6),
    "pipe2 top (x 600-648, row 7)": ok & (x >= 600) & (x <= 648) & (row == 7),
    "stair1 top (x 2190-2212, row 6)": ok & (x >= 2190) & (x <= 2212) & (row == 6),
    "stair2 top (x 2410-2450, row 6)": ok & (x >= 2410) & (x <= 2450) & (row == 6),
    "floor, fast": ok & (row == 10) & stand,
}
for k, m in places.items():
    print(f"{k}: n={m.sum()}  episodes {len(set(t['episode'][m]))}")
names = list(places)
on = np.stack([(h[places[k]] > 0.5).mean(0) for k in names], 1)
mean = np.stack([h[places[k]].mean(0) for k in names], 1)
allon = (h[ok] > 0.5).mean(0)
A = [2, 4, 5, 7, 9]
N = [0, 1, 3, 6, 8, 10, 11]
dA = W8[A].mean(0) - W8[N].mean(0)
for target in (0, 4, 3):
    others = [i for i in range(len(names)) if i != target]
    score = on[:, target] - on[:, others].max(1) - allon
    print(f"\nunits for '{names[target]}': unit | on-rate at each place | on-rate anywhere | mean act here | dA")
    for u in np.argsort(-score)[:12]:
        print(f"  {u:4d} | {on[u]} | {allon[u]:.3f} | {mean[u, target]:6.2f} | {dA[u]:+.2f}")
