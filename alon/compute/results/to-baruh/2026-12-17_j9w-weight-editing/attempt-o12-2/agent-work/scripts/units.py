"""Hidden-unit statistics and situation selectivity for a call.
python units.py CALLDIR"""
import json
import sys

import numpy as np

np.set_printoptions(precision=3, suppress=True, linewidth=200)
A = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
d = sys.argv[1]
t = np.load(f"{d}/trace.npz")
w = dict(np.load(f"{d}/weights.npz"))
H = t["hidden"].astype(np.float32)
ep, xb = t["episode"], t["x_before"]
act = (H > 0).mean(0)
print("units ever active:", int((H.max(0) > 0).sum()), " active >1% of decisions:", int((act > 0.01).sum()),
      " >10%:", int((act > 0.1).sum()), " >50%:", int((act > 0.5).sum()))
W9 = w["9.weight"]
# contribution magnitude of each unit to action differences: std over decisions of hidden*W9dev
dev = W9 - W9.mean(0, keepdims=True)
contrib = H.std(0) * np.abs(dev).max(0)
o = np.argsort(-contrib)[:25]
print("units with largest action-difference influence (std(h)*max|W9 dev|):")
for h in o:
    print(f"  h{h:3d} active {act[h]:.2f} mean {H[:, h].mean():.2f} max {H[:, h].max():.2f}  infl {contrib[h]:.3f}  best-act {A[int(np.argmax(dev[:, h]))]} worst-act {A[int(np.argmin(dev[:, h]))]}")
