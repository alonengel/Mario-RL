"""Lenient search: conv features whose 20% quantile, with an enemy at a given screen column bin, exceeds the 99.9%
quantile on frames without that enemy.  kind = koopa | goomba"""
import sys
import numpy as np
sys.path.insert(0, "work")
from goomba import goomba_cols
np.set_printoptions(linewidth=250, precision=2, suppress=True)
kind = sys.argv[1]; calls = [int(c) for c in sys.argv[2].split(",")]
def koopa_col(p):
    p = p.astype(int); b = p[65:72] >= 155; cnt = b.sum(0)
    for c in range(2, 82):
        if cnt[c] >= 5 and cnt[c-2] <= 1 and cnt[c+2] <= 1 and (p[60:64, c-1:c+2] == 137).all(): return c
    return -1
Xs, cs, xs, vs, ns = [], [], [], [], []
for call in calls:
    f = np.load(f"work/feats_{call:03d}.npz"); t = np.load(f"log/calls/{call:03d}/trace.npz")
    if kind == "koopa":
        col = np.array([koopa_col(p) for p in t["picture"]], float); n = (col >= 0).astype(int)
        col[~((t["x_before"] >= 1540) & (t["x_before"] <= 1690))] = -1
    else:
        g = [goomba_cols(p) for p in t["picture"]]
        col = np.array([gg[0] if len(gg) else -1 for gg in g], float); n = np.array([len(gg) for gg in g])
    Xs.append(f["feats"].astype(np.float32)); cs.append(col); xs.append(t["x_before"]); vs.append(f["valid"]); ns.append(n)
X = np.concatenate(Xs); col = np.concatenate(cs); xb = np.concatenate(xs); valid = np.concatenate(vs); n = np.concatenate(ns)
if kind == "koopa":
    none = valid & ((xb < 1500) | (xb > 1720))
else:
    none = valid & (n == 0)
bins = [(46, 50), (50, 54), (54, 58), (58, 62), (62, 66), (66, 70), (70, 76), (76, 84)]
cnt = [int((valid & (col >= a) & (col < b)).sum()) for a, b in bins]
print("kind", kind, "| frames without:", none.sum(), "| frames per column bin:", dict(zip([f"{a}-{b}" for a, b in bins], cnt)))
q999 = np.quantile(X[none], 0.999, axis=0); act = (X[none] > 0.05).mean(0)
res = []
for bi, (a, b) in enumerate(bins):
    m = valid & (col >= a) & (col < b)
    if m.sum() < 12: continue
    q20 = np.quantile(X[m], 0.2, axis=0); mean = X[m].mean(0)
    sc = q20 - q999
    for i in np.argsort(-sc)[:6]:
        res.append((sc[i], i, a, b, q20[i], mean[i]))
res.sort(key=lambda z: -z[0])
for sc, i, a, b, q20, mean in res[:24]:
    c, r, k = i // 49, (i % 49) // 7, i % 7
    prof = " ".join(f"{X[valid & (col >= lo) & (col < hi), i].mean():.2f}" if (valid & (col >= lo) & (col < hi)).sum() > 5 else " nan" for lo, hi in bins)
    print(f"ch{c}[{r},{k}] enemy at col {a}-{b}: q20 {q20:.2f} mean {mean:.2f} | without: q999 {q999[i]:.2f} active {act[i]:.4f} | score {sc:+.2f} | mean by col bin: {prof}")
