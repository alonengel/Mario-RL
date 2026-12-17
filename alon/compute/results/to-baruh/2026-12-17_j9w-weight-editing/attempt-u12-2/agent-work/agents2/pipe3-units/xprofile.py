"""Activity of selected units across the level (all three calls, unique rows, current network):
fraction active and mean activation per x bin. python xprofile.py UNITS"""
import sys

import numpy as np

from common import ME, NETS, load_call, load_net, pre

units = [int(u) for u in sys.argv[1].split(",")]
w = load_net(NETS[2])
X, Hh = [], []
for c in (0, 1, 2):
    d = load_call(c)
    cl = np.load(ME / f"classes{c:03d}.npz")
    m = ~cl["dup"] & d["exact"]
    X.append(d["x_before"][m])
    Hh.append(np.maximum(pre(w, d["feat"][m])[:, units], 0))
X = np.concatenate(X)
Hh = np.concatenate(Hh)
edges = [0, 200, 300, 400, 440, 480, 560, 600, 641, 660, 670, 680, 690, 700, 712, 723, 770, 800, 850, 900, 950, 1100,
         1300, 1600]
print("x bin       n   | " + " ".join(f"{u:>12d}" for u in units))
for a, b in zip(edges[:-1], edges[1:]):
    m = (X >= a) & (X < b)
    if m.sum() == 0:
        continue
    print(f"{a:4d}-{b:4d} {m.sum():6d} | " + " ".join(
        f"{100 * (Hh[m, k] > 0).mean():4.0f}% {Hh[m, k].mean():6.2f}" for k in range(len(units))))
