"""Where does the new unit 401 of an edited network fire? (all recorded states, calls 0-2)"""
import sys

import numpy as np

from common import feats, net, qh, trace

w = net(sys.argv[1])
H, X = [], []
for c in (0, 1, 2):
    q, h, z = qh(w, feats(c)[0])
    H.append(h[:, 401])
    X.append(trace(c)["x_before"])
H, X = np.concatenate(H), np.concatenate(X)
print(f"unit 401 active in {(H > 0).sum()} of {len(H)} recorded states")
for lo, hi in ((0, 1000), (1000, 1060), (1060, 1104), (1104, 1140), (1140, 1300), (1300, 1340), (1340, 1376), (1376, 1424),
               (1424, 1480), (1480, 2000)):
    m = (X >= lo) & (X < hi)
    v = H[m]
    if m.sum():
        print(f"x {lo:4d}-{hi:4d}: n={m.sum():5d} active {100 * (v > 0).mean():5.1f}%  mean {v.mean():5.2f}  max {v.max():5.2f}")
