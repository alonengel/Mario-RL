"""Dead hidden units of a trace: never active.  Shows row norm and how far below zero they stay."""
import sys
import numpy as np
call = sys.argv[1]
w = dict(np.load(f"log/calls/{call}/weights.npz"))
t = np.load(f"log/calls/{call}/trace.npz")
Fz = np.load(f"work/feat_{call}.npz")
H = t["hidden"]
dead = np.flatnonzero((H > 0).sum(0) == 0)
f = Fz["feat"][Fz["valid"]].astype(np.float32)
z = f @ w["7.weight"][dead].T + w["7.bias"][dead]
norm = np.linalg.norm(w["7.weight"][dead], axis=1)
d9 = w["9.weight"][1, dead] - w["9.weight"][0, dead]
order = np.argsort(norm)
print("dead units:", len(dead))
print("unit  rownorm  bias   max preact  mean preact   d9")
for j in order[:25]:
    print(f"{dead[j]:4d}  {norm[j]:6.3f} {w['7.bias'][dead[j]]:6.3f}  {z[:, j].max():8.3f}  {z[:, j].mean():8.3f}  {d9[j]:6.3f}")
