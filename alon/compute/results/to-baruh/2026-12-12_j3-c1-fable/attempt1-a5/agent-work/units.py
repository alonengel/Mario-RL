"""Rank hidden units by their contribution to dq = Q1 - Q0 on a trace."""
import sys
import numpy as np

call = sys.argv[1]
w = dict(np.load("base.npz")) if len(sys.argv) < 3 else dict(np.load(sys.argv[2]))
t = np.load(f"log/calls/{call}/trace.npz")
H = t["hidden"].astype(np.float32)
q = t["q"]; xb = t["x_before"]
d9 = w["9.weight"][1] - w["9.weight"][0]
db = w["9.bias"][1] - w["9.bias"][0]
C = H * d9[None]
dq = q[:, 1] - q[:, 0]
print("recon err", np.abs(C.sum(1) + db - dq).max(), "bias diff", db)
print("active frac overall:", (H > 0).mean())
dead = np.flatnonzero((H > 0).mean(0) == 0)
print("never-active units:", len(dead), dead[:60])
rare = np.flatnonzero(((H > 0).mean(0) > 0) & ((H > 0).mean(0) < 0.01))
print("rarely-active (<1%) units:", len(rare))
imp = np.abs(C).mean(0)
order = np.argsort(-imp)
print("unit  d9     meanH   maxH   act%   mean|c|  mean c   std c")
for h in order[:60]:
    print(f"{h:4d} {d9[h]:6.3f} {H[:, h].mean():7.3f} {H[:, h].max():7.2f} {(H[:, h] > 0).mean() * 100:5.1f} {imp[h]:8.4f} {C[:, h].mean():8.4f} {C[:, h].std():7.4f}")
print("sum of mean c over all units", C.mean(0).sum(), " std of dq", dq.std(), "mean dq", dq.mean())
print("cumulative share of mean|c| by top-k:", [(k, round(float(imp[order[:k]].sum() / imp.sum()), 3)) for k in (5, 10, 20, 40, 80, 160)])
