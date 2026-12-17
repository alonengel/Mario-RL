"""Pre-activation (z) profiles of selected units across the level (unique rows, current network):
median and p90 per x bin, plus for the gap bins split by motion class. python zprofile.py UNITS"""
import sys

import numpy as np

from common import ME, NETS, load_call, load_net, pre

units = [int(u) for u in sys.argv[1].split(",")]
w = load_net(NETS[2])
X, Z, C, H = [], [], [], []
for c in (0, 1, 2):
    d = load_call(c)
    cl = np.load(ME / f"classes{c:03d}.npz")
    tr = np.load(ME / f"track{c:03d}.npz")
    m = ~cl["dup"] & d["exact"]
    X.append(d["x_before"][m])
    Z.append(pre(w, d["feat"][m])[:, units])
    C.append(cl["cls"][m])
    H.append(tr["height"][m])
X = np.concatenate(X); Z = np.concatenate(Z); C = np.concatenate(C); H = np.concatenate(H)
edges = [0, 200, 300, 400, 440, 480, 560, 600, 641, 660, 670, 680, 690, 700, 712, 723, 770, 800, 850, 900, 950, 1100,
         1300, 1600]
print("x bin       n   | " + " ".join(f"{u:>16d}" for u in units) + "   (median / p90 / max)")
for a, b in zip(edges[:-1], edges[1:]):
    m = (X >= a) & (X < b)
    if m.sum() == 0:
        continue
    print(f"{a:4d}-{b:4d} {m.sum():6d} | " + " ".join(
        f"{np.median(Z[m, k]):5.1f}/{np.percentile(Z[m, k], 90):5.1f}/{Z[m, k].max():5.1f}" for k in range(len(units))))
np.savez(ME / "zprofile_cache.npz", X=X, Z=Z, C=C, H=H, units=np.array(units))
