"""Which conv features drive a hidden unit in a given set of recorded decisions?
usage: c4_unitinputs.py UNIT CALL X0 X1 [ntop]   (decisions of the call with X0 <= x <= X1 where the unit is active)"""
import sys

import numpy as np

h, call, x0, x1 = (int(v) for v in sys.argv[1:5])
ntop = int(sys.argv[5]) if len(sys.argv) > 5 else 15
w = dict(np.load("base.npz"))
W7, b7, W9 = w["7.weight"], w["7.bias"], w["9.weight"]
t = np.load(f"log/calls/{call:03d}/trace.npz")
z = np.load(f"work/feat_{call:03d}.npz")
F, valid = z["feat"].astype(np.float32), z["valid"]
x = t["x_before"]
pre = F @ W7[h] + b7[h]
m = valid & (x >= x0) & (x <= x1) & (pre > 0.5)
print(f"unit {h}: W9 = ({W9[0, h]:.2f}, {W9[1, h]:.2f}), bias {b7[h]:.2f}; active (>0.5) in {int(m.sum())} decisions of the window, mean {pre[m].mean():.2f}; "
      f"active in {int((valid & (pre > 0.5)).sum())} of all {int(valid.sum())}")
C = F[m] * W7[h]
mean = C.mean(0)
print("strongest positive inputs (feature (ch,row,col): mean contribution, weight, mean activation):")
for f in np.argsort(-mean)[:ntop]:
    print(f"   {f:5d} ({f // 49:2d},{(f % 49) // 7},{f % 7}): {mean[f]:+.2f}  w {W7[h, f]:+.2f}  act {F[m, f].mean():.2f}")
print("strongest negative inputs:")
for f in np.argsort(mean)[:8]:
    print(f"   {f:5d} ({f // 49:2d},{(f % 49) // 7},{f % 7}): {mean[f]:+.2f}  w {W7[h, f]:+.2f}  act {F[m, f].mean():.2f}")
