import sys
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
calls = [int(c) for c in sys.argv[1].split(",")]
Xs, prs, pls, xs, val = [], [], [], [], []
for call in calls:
    t = np.load(f"log/calls/{call:03d}/trace.npz"); p = np.load(f"work/pit_{call:03d}.npz"); f = np.load(f"work/feats_{call:03d}.npz")
    Xs.append(f["feats"].astype(np.float32).reshape(-1, 64, 7, 7)); prs.append(p["pr"]); pls.append(p["pl"]); xs.append(t["x_before"]); val.append(f["valid"])
X = np.concatenate(Xs); pr = np.concatenate(prs); pl = np.concatenate(pls); xb = np.concatenate(xs); valid = np.concatenate(val)
feats = [(40,6,0),(40,6,1),(40,6,2),(40,6,3),(43,6,0),(43,6,1),(43,6,2),(43,6,3),(37,6,0),(37,6,1),(37,6,2),(33,6,0),(33,6,1),(33,6,2),(19,5,0),(19,5,1),(19,5,2),(3,6,0),(3,6,1),(3,6,2)]
print("no-pit false positives (frac>0.02, max):")
nop = valid & (pl < 0)
for c, r, k in feats:
    a = X[nop, c, r, k]
    print(f"  ch{c}[{r},{k}]: {np.mean(a > 0.02):.4f} max {a.max():.2f}  x bins {np.unique((xb[nop][a > 0.02] // 40) * 40).tolist()[:14]}")
for name, lo, hi in (("after pit1", 1100, 1240), ("after pit2", 1380, 1530)):
    print("==", name, "by right-edge column R=pr+1;  cols: " + " ".join(f"{c}:{r},{k}" for c, r, k in feats))
    for R in range(50, 3, -1):
        m = valid & (xb >= lo) & (xb < hi) & (pr + 1 == R) & (pl >= 0)
        if m.sum() == 0: continue
        print(f"  R {R:2d} n {m.sum():3d} x~{xb[m].mean():6.0f} | " + " ".join(f"{X[m, c, r, k].mean():4.2f}" if X[m, c, r, k].mean() > 0.005 else "  . " for c, r, k in feats))
