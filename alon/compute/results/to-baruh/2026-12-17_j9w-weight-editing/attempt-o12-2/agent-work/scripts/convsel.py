"""Conv-feature selectivity for pipe-4 top vs. everything else.
python convsel.py CALLDIR:FEATS[,CALLDIR:FEATS...]"""
import sys

import numpy as np

F, X, PM = [], [], []
for pair in sys.argv[1].split(","):
    d, fp = pair.split(":")
    t = np.load(f"{d}/trace.npz")
    f = np.load(fp)
    idx = f["idx"]
    ep, xb = t["episode"], t["x_before"]
    pm = np.zeros(len(ep), int)
    for e in np.unique(ep):
        m = np.flatnonzero(ep == e)
        acc = np.maximum.accumulate(xb[m])
        pm[m] = np.concatenate([[0], acc[:-1]])
    F.append(f["feats"].astype(np.float32))
    X.append(xb[idx])
    PM.append(pm[idx])
F, X, PM = np.concatenate(F), np.concatenate(X), np.concatenate(PM)
top4 = (X >= 912) & (X <= 928) & (PM >= 899)
near4 = (X >= 880) & (X <= 960) & ~top4
top3 = (X >= 728) & (X <= 770)
rest = ~top4
print("top4", top4.sum(), "near4", near4.sum(), "top3", top3.sum(), "rest", rest.sum())
mt = F[top4].mean(0)
mn = F[top4].min(0)
p999 = np.percentile(F[rest], 99.9, axis=0)
mx = F[rest].max(0)
score = mn - mx
o = np.argsort(-score)[:15]
print("feature (c,row,col)  min(top4) mean(top4) | max(rest) p99.9(rest) | max(top3) max(near4)")
for j in o:
    c, r = divmod(j, 49)
    r, col = divmod(r, 7)
    print(f"{j:5d} ({c:2d},{r},{col})  {mn[j]:6.2f} {mt[j]:6.2f} | {mx[j]:6.2f} {p999[j]:6.2f} | {F[top3, j].max():6.2f} {F[near4, j].max():6.2f}")
