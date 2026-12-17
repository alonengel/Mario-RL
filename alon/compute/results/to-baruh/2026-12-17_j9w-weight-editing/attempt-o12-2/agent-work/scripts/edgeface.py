"""Still states: left screen edge vs pipe face, which units separate them?
python edgeface.py CALLDIR[,CALLDIR]"""
import sys

import numpy as np

H, X, ST = [], [], []
for d in sys.argv[1].split(","):
    t = np.load(f"{d}/trace.npz")
    ep, xb = t["episode"], t["x_before"]
    st = np.r_[False, (ep[1:] == ep[:-1]) & (xb[1:] == xb[:-1])]
    H.append(t["hidden"].astype(np.float32)); X.append(xb); ST.append(st)
H, X, ST = np.concatenate(H), np.concatenate(X), np.concatenate(ST)
edge = ST & (((X >= 608) & (X <= 619)) | ((X >= 808) & (X <= 819)))
face = ST & (((X >= 718) & (X <= 723)) | ((X >= 894) & (X <= 899)) | ((X >= 590) & (X <= 595)))
print("edge", edge.sum(), "face", face.sum())
alive = np.flatnonzero(H.max(0) > 0)
for name, a, b in (("edge-only", edge, face), ("face-only", face, edge)):
    sep = np.percentile(H[a], 10, axis=0) - np.percentile(H[b], 90, axis=0)
    o = alive[np.argsort(-sep[alive])][:8]
    print(name)
    for h in o:
        print(f"  h{h:3d}  p10/mean in: {np.percentile(H[a, h], 10):6.1f}/{H[a, h].mean():6.1f}   p90/mean other: {np.percentile(H[b, h], 90):6.1f}/{H[b, h].mean():6.1f}"
              f"   all-states mean {H[:, h].mean():5.1f} frac>0 {(H[:, h] > 0).mean():.2f}")
