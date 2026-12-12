import sys
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
calls = [int(c) for c in sys.argv[1].split(",")]
PIPES = [448, 608, 736, 912]
feats = [(60,5,6),(60,5,5),(60,5,4),(60,5,3),(62,4,4),(7,5,3),(7,5,4),(22,5,5),(7,5,6),(7,5,5)]
Xs, xs, vs, es, ds = [], [], [], [], []
for call in calls:
    f = np.load(f"work/feats_{call:03d}.npz"); t = np.load(f"log/calls/{call:03d}/trace.npz")
    Xs.append(f["feats"].astype(np.float32).reshape(-1, 64, 7, 7)); xs.append(t["x_before"]); vs.append(f["valid"]); es.append(t["episode"] + 100 * call); ds.append(t["q"][:, 1] - t["q"][:, 0])
X = np.concatenate(Xs); xb = np.concatenate(xs); valid = np.concatenate(vs); ep = np.concatenate(es); d = np.concatenate(ds)
print("features: " + " ".join(f"{c}[{r},{k}]" for c, r, k in feats))
for j, P in enumerate(PIPES):
    print(f"== pipe {j+1} at x={P}:  dx: n | mean(min) per feature | native d mean")
    for dx0 in range(126, 6, -7):
        m = valid & (P - xb >= dx0) & (P - xb < dx0 + 7)
        if m.sum() < 3: continue
        print(f"  dx {dx0:3d}-{dx0+6:3d} n {m.sum():3d} | " + " ".join(f"{X[m, c, r, k].mean():4.2f}({X[m, c, r, k].min():4.2f})" for c, r, k in feats) + f" | d {d[m].mean():+5.2f}")
out = valid & ((xb < 440) | (xb > 930))
print("activity outside the pipe zone (x<440 or x>930): frac>0.05, max, x bins")
for c, r, k in feats:
    a = X[:, c, r, k]
    print(f"  ch{c}[{r},{k}]: {np.mean(a[out] > 0.05):.4f} max {a[out].max():.2f} {np.unique((xb[out & (a > 0.05)] // 50) * 50).tolist()}")
