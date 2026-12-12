import sys
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
calls = [int(c) for c in sys.argv[1].split(",")]
def koopa_col(p):
    p = p.astype(int)
    b = p[65:72] >= 155            # rows 65..71
    cnt = b.sum(0)
    for c in range(2, 82):
        if cnt[c] >= 5 and cnt[c-2] <= 1 and cnt[c+2] <= 1 and (p[60:64, c-1:c+2] == 137).all():
            return c
    return -1
Xs, ks, xs, vs = [], [], [], []
for call in calls:
    f = np.load(f"work/feats_{call:03d}.npz"); t = np.load(f"log/calls/{call:03d}/trace.npz")
    k = np.array([koopa_col(p) for p in t["picture"]])
    Xs.append(f["feats"].astype(np.float32)); ks.append(k); xs.append(t["x_before"]); vs.append(f["valid"])
    print("call", call, "koopa frames", (k >= 0).sum(), "x bins", {int(a): int(n) for a, n in zip(*np.unique((t["x_before"][k >= 0] // 50) * 50, return_counts=True))})
X = np.concatenate(Xs).reshape(-1, 64, 7, 7); kc = np.concatenate(ks); xb = np.concatenate(xs); valid = np.concatenate(vs)
real = valid & (kc >= 0) & (xb >= 1540) & (xb <= 1680)
none = valid & ~((xb >= 1520) & (xb <= 1700))
print("real koopa frames", real.sum())
bins = [(44, 50), (50, 56), (56, 62), (62, 68), (68, 74), (74, 82)]
res = []
for ch in range(64):
    for r in (4, 5, 6):
        for k in range(3, 7):
            a = X[:, ch, r, k]
            q999 = np.quantile(a[none], 0.999); fr = np.mean(a[none] > 0.05)
            tab = [(a[real & (kc >= lo) & (kc < hi)].mean() if (real & (kc >= lo) & (kc < hi)).sum() > 3 else np.nan) for lo, hi in bins]
            mn = [(a[real & (kc >= lo) & (kc < hi)].min() if (real & (kc >= lo) & (kc < hi)).sum() > 3 else np.nan) for lo, hi in bins]
            res.append((np.nanmax(mn) - q999, ch, r, k, q999, fr, tab, mn))
res.sort(key=lambda z: -z[0])
print("bins", bins, "n per bin", [int((real & (kc >= lo) & (kc < hi)).sum()) for lo, hi in bins])
for sc, ch, r, k, q999, fr, tab, mn in res[:16]:
    print(f"ch{ch}[{r},{k}] score {sc:+.2f} | elsewhere q999 {q999:.2f} active {fr:.4f} | mean by koopa col: " + " ".join(f"{v:.2f}" for v in tab) + " | min: " + " ".join(f"{v:.2f}" for v in mn))
np.save("work/koopa_cols.npy", kc)
