"""Pre-activations (try1, exact) of chosen units at the MID jump rows (k0..k3 of the 11 arrivals) versus the
distribution over all other valid rows of both calls, by x region and ground/air.
Usage: python work/analysis/late/l13_preact.py U[,U...]"""
import sys
import numpy as np
from latelib import load, HERE

units = [int(u) for u in sys.argv[1].split(",")]
CASES = [(1, 9, 130, "D"), (1, 10, 224, "D"), (1, 13, 124, "D"), (0, 9, 133, "D"), (0, 12, 267, "D"),
         (1, 3, 199, "P"), (1, 5, 295, "P"), (1, 24, 299, "P"), (1, 6, 183, "P"), (1, 26, 191, "P"), (0, 2, 352, "P")]
P, X, G, mark = [], [], [], []
for call in (0, 1):
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    r = c["rows"]
    P.append(c["pre"][:, units])
    X.append(tr["x_before"][r])
    G.append(z["on_ground"][r])
    mk = np.full(len(r), -1)
    pos = {rr: j for j, rr in enumerate(r)}
    for cc, e, s0, oc in CASES:
        if cc != call:
            continue
        for k in range(4):
            m = np.flatnonzero((tr["episode"] == e) & (tr["step"] == s0 + k))
            if len(m) and int(m[0]) in pos:
                mk[pos[int(m[0])]] = k
    mark.append(mk)
P, X, G, M = map(np.concatenate, (P, X, G, mark))
for j, u in enumerate(units):
    print(f"unit {u}")
    for k in range(4):
        v = P[M == k, j]
        print(f"  MID k{k}: " + " ".join(f"{a:+.1f}" for a in v))
    other = M < 0
    for a, b in ((0, 200), (200, 330), (330, 615), (615, 740), (740, 915), (915, 1110), (1110, 1150), (1150, 1250),
                 (1250, 1380), (1380, 1500), (1500, 2000)):
        m = other & (X >= a) & (X < b)
        if m.any():
            v = P[m, j]
            print(f"  other x {a}-{b} n {m.sum():5d}: p50 {np.percentile(v,50):+6.1f} p90 {np.percentile(v,90):+6.1f} "
                  f"p99 {np.percentile(v,99):+6.1f} max {v.max():+6.1f}")
