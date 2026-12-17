"""Pre-activation of unit 37 (s2) along pit approaches, by distance to the edge and phase; and elsewhere."""
from pathlib import Path

import numpy as np

from common import HAS_A, feats, net, pre, trace

HERE = Path(__file__).resolve().parent
w = net("s2")
U = [37, 447]
Z, X, P = {}, {}, {}
for c in (0, 1, 2):
    f, ex, _ = feats(c)
    Z[c] = pre(w, f)[:, U]
    X[c] = trace(c)["x_before"]
D = np.load(HERE / "data.npz")
z = np.stack([Z[c][i] for c, i in zip(D["call"], D["tidx"])])
x = D["x"]
feet = D["feet"]
ahead = np.where(x < 1140, 1104 - x, 1376 - x)
ph = np.where((feet >= 71) & (feet <= 73), "G", np.where(feet >= 74, "P", np.where(np.isfinite(feet), "A", "?")))
print("unit 37 pre-activation by distance to the next pit edge (ahead, px) and phase (G ground / A air):")
for lo, hi in ((-48, -24), (-24, -12), (-12, 0), (0, 6), (6, 12), (12, 18), (18, 24), (24, 36), (36, 48), (48, 72), (72, 96), (96, 130)):
    for pp in ("G", "A"):
        m = (ahead > lo) & (ahead <= hi) & (ph == pp)
        for pit in (1, 2):
            mm = m & ((x < 1140) if pit == 1 else (x >= 1140))
            if mm.sum() >= 2:
                v = z[mm, 0]
                print(f"  pit{pit} ahead ({lo:4d},{hi:4d}] {pp}: n={mm.sum():3d} z37 min {v.min():6.1f} p10 {np.percentile(v, 10):6.1f} med {np.median(v):6.1f} max {v.max():6.1f}")
allz = np.concatenate([Z[c][:, 0] for c in (0, 1, 2)])
allx = np.concatenate([X[c] for c in (0, 1, 2)])
print("elsewhere (all calls): z37 quantiles p50/p90/p99/max by x range")
for lo, hi in ((0, 250), (250, 450), (450, 650), (650, 900), (900, 1000), (1140, 1300), (1430, 2000)):
    m = (allx >= lo) & (allx < hi)
    v = allz[m]
    print(f"  x {lo}-{hi}: n={m.sum():5d} p50 {np.percentile(v, 50):6.1f} p90 {np.percentile(v, 90):6.1f} p99 {np.percentile(v, 99):6.1f} max {v.max():6.1f}")
