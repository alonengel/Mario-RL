"""Profile of hidden units over the level (current network s2): activation by x bin, plus W9 column.
python unit_profile.py U [U ...]"""
import sys

import numpy as np

from common import NAMES, feats, net, qh, trace

w = net("s2")
units = [int(u) for u in sys.argv[1:]]
H, X, MQ = [], [], []
for c in (0, 1, 2):
    f, ex, _ = feats(c)
    q, h, z = qh(w, f)
    H.append(h[:, units])
    X.append(trace(c)["x_before"])
    MQ.append(q.max(1))
H = np.concatenate(H)
X = np.concatenate(X)
MQ = np.concatenate(MQ)
bins = [0, 100, 200, 250, 300, 350, 400, 450, 500, 560, 600, 650, 700, 730, 760, 800, 850, 900, 950, 1000, 1030, 1060, 1080,
        1090, 1100, 1110, 1136, 1180, 1230, 1280, 1310, 1330, 1350, 1360, 1370, 1380, 1400, 1430, 1480, 1600, 2000]
for k, u in enumerate(units):
    print(f"unit {u}: W9 = " + " ".join(f"{NAMES[a]}:{w['9.weight'][a, u]:+.3f}" for a in range(12)))
    print("   x-bin: frac active / mean / p90  (normal states maxQ>40 only)")
    line = []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (X >= b0) & (X < b1) & (MQ > 40)
        if m.sum() < 5:
            continue
        v = H[m, k]
        line.append(f"{b0}-{b1}:{(v > 0).mean():.2f}/{v.mean():.1f}/{np.percentile(v, 90):.1f}")
    for j in range(0, len(line), 6):
        print("     " + "  ".join(line[j:j + 6]))
