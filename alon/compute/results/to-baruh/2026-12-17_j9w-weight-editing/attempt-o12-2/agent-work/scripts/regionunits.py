"""Units selective for an x region (by recorded hidden activations).
python regionunits.py CALLDIR[,CALLDIR] X0 X1"""
import sys

import numpy as np

H, X = [], []
for d in sys.argv[1].split(","):
    t = np.load(f"{d}/trace.npz")
    H.append(t["hidden"].astype(np.float32)); X.append(t["x_before"])
H, X = np.concatenate(H), np.concatenate(X)
x0, x1 = int(sys.argv[2]), int(sys.argv[3])
m = (X >= x0) & (X <= x1)
alive = np.flatnonzero(H.max(0) > 0)
mi, p99o, mxo = H[m].mean(0), np.percentile(H[~m], 99, axis=0), H[~m].max(0)
fi = (H[m] > 0).mean(0)
score = mi - p99o
o = alive[np.argsort(-score[alive])][:12]
print(f"in region: {m.sum()}  outside: {(~m).sum()}")
print("unit  mean_in  frac_in | p99_out  max_out  frac_out")
for h in o:
    print(f"h{h:3d}  {mi[h]:6.1f}  {fi[h]:.2f} | {p99o[h]:6.1f} {mxo[h]:6.1f}  {(H[~m, h] > 0).mean():.2f}")
