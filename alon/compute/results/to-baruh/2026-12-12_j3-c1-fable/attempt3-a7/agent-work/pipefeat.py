"""Tuning of conv3 features vs the distance to the next pipe (dx = pipe left edge - Mario x)."""
import sys
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
calls = [int(c) for c in sys.argv[1].split(",")]
PIPES = [448, 608, 736, 912]
Xs, xs, vs, es = [], [], [], []
for call in calls:
    f = np.load(f"work/feats_{call:03d}.npz"); t = np.load(f"log/calls/{call:03d}/trace.npz")
    Xs.append(f["feats"].astype(np.float32)); xs.append(t["x_before"]); vs.append(f["valid"]); es.append(t["episode"] + 100 * call)
X = np.concatenate(Xs); xb = np.concatenate(xs); valid = np.concatenate(vs); ep = np.concatenate(es)
N = len(xb)
dx = np.full(N, 9999.0)
for P in PIPES:
    m = (xb < P - 8) & (xb > P - 170)
    dx[m] = np.minimum(dx[m], P - xb[m])
which = np.zeros(N, int)
for j, P in enumerate(PIPES):
    which[(xb < P - 8) & (xb > P - 170)] = j
far = valid & (dx > 9000) & ~((xb > 400) & (xb < 960))      # frames with no pipe ahead on screen at all
bins = [(16, 30), (30, 44), (44, 58), (58, 72), (72, 86), (86, 100), (100, 114), (114, 128), (128, 142)]
res = []
for i in range(3136):
    c, r, k = i // 49, (i % 49) // 7, i % 7
    if r < 4: continue
    a = X[:, i]
    q999 = np.quantile(a[far], 0.999)
    best = -9; bb = None
    for lo, hi in bins:
        mins = []
        for j in range(4):
            m = valid & (which == j) & (dx >= lo) & (dx < hi)
            mins.append(np.quantile(a[m], 0.2) if m.sum() > 8 else np.nan)
        v = np.nanmin(mins[1:])      # pipes 2-4 (tall pipes)
        if v - q999 > best: best = v - q999; bb = (lo, hi, mins)
    res.append((best, i, q999, bb))
res.sort(key=lambda z: -z[0])
for best, i, q999, (lo, hi, mins) in res[:25]:
    c, r, k = i // 49, (i % 49) // 7, i % 7
    a = X[:, i]
    prof = []
    for lo2, hi2 in bins:
        m = valid & (dx >= lo2) & (dx < hi2) & (which >= 1)
        prof.append(a[m].mean())
    print(f"ch{c}[{r},{k}] score {best:+.2f} at dx {lo}-{hi} (q20 per pipe {np.array(mins)}) | far q999 {q999:.2f} active {np.mean(a[far] > 0.05):.4f} | mean by dx bin (pipes 2-4): " + " ".join(f"{v:.2f}" for v in prof))
