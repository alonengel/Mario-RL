"""Distribution of unit 153 (post-ReLU) by context, and dead units usable as a free slot.
Usage: python h153_dist.py CALL"""
import sys
import numpy as np
from common import load, base, HERE

call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
res, tr, z = load(call)
w = base()
H = tr["hidden"].astype(np.float32)
h = H[:, 153]
xb = tr["x_before"]
og = z["on_ground"].astype(bool)
dy = z["dy"]
K = dict(np.load(HERE / f"ksince_{call:03d}.npz"))
ks = K["ksince"]
x0 = K["x0"]
pz = ((x0 >= 640) & (x0 < 722)) | ((x0 >= 820) & (x0 < 898))
ctx = {
    "pipe34 early ascent (k1-3)": (ks >= 1) & (ks <= 3) & pz,
    "pipe34 zone falling": ~og & (dy > 0) & (((xb >= 640) & (xb < 722)) | ((xb >= 820) & (xb < 898))),
    "pipe34 zone ground": og & (((xb >= 640) & (xb < 716)) | ((xb >= 820) & (xb < 892))),
    "x200-330 rising": ~og & (dy < 0) & (xb >= 200) & (xb < 330),
    "x200-330 falling": ~og & (dy > 0) & (xb >= 200) & (xb < 330),
    "x200-330 ground": og & (xb >= 200) & (xb < 330),
    "x944-1100 air": ~og & (xb >= 944) & (xb < 1100),
    "x944-1100 ground": og & (xb >= 944) & (xb < 1100),
    "x500-600 air": ~og & (xb >= 500) & (xb < 600),
    "x1100+ all": xb >= 1100,
}
print("context: n | percentiles of h153 (10/50/90) | frac > 8, > 12, > 16")
for k, m in ctx.items():
    v = h[m]
    if v.size:
        print(f"  {k:28s} {v.size:5d} | {np.percentile(v,10):5.1f} {np.percentile(v,50):5.1f} {np.percentile(v,90):5.1f} | "
              f"{(v > 8).mean():.2f} {(v > 12).mean():.2f} {(v > 16).mean():.2f}")
dead = np.flatnonzero(H.max(0) == 0)
W9 = w["9.weight"]
print(f"\nunits with zero activation on all {len(h)} recorded rows: {len(dead)}")
l2 = np.sqrt((w['7.weight'][dead].astype(np.float64) ** 2).sum(1))
c9 = np.abs(W9[:, dead]).max(0)
for u, a, b in list(zip(dead, l2, c9))[:12]:
    print(f"  unit {u}: 7.weight row L2 {a:.2f}, 7.bias {w['7.bias'][u]:+.3f}, max|9.weight col| {b:.3f}")
