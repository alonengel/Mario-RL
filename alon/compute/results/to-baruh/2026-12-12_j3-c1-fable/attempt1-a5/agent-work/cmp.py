"""Compare native dq with a candidate network on recorded frames of a call.
python work/cmp.py CALL CAND.npz X0 X1 [ep ...]"""
import sys
import numpy as np
sys.path.insert(0, "work")
from shift_lib import dq_of

call, cand, x0, x1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
eps = [int(v) for v in sys.argv[5:]]
w = dict(np.load(cand))
t = np.load(f"log/calls/{call}/trace.npz")
Fz = np.load(f"work/feat_{call}.npz")
P = np.load(f"work/pos_{call}.npz")
Z = np.load(f"work/pit_{call}.npz")
ep, xb, q, act, rnd = t["episode"], t["x_before"], t["q"], t["action"], t["random"]
d0 = q[:, 1] - q[:, 0]
m = (xb >= x0) & (xb <= x1) & Fz["valid"]
if eps:
    m &= np.isin(ep, eps)
idx = np.flatnonzero(m)
d1, _ = dq_of(w, Fz["feat"][idx].astype(np.float32))
last = -1
for j, i in enumerate(idx):
    if ep[i] != last:
        last = ep[i]
        print(f"--- ep {last}")
        print("    x  pose row col gapL  a   native   cand")
    flag = "" if (d0[i] > 0) == (d1[j] > 0) else ("  -> JUMP" if d1[j] > 0 else "  -> stay")
    print(f"{xb[i]:5d}  {'air ' if P['air'][i] else 'walk'} {P['row'][i]:3d} {P['col'][i]:3d} {Z['left'][i]:3d}   {act[i]}{'R' if rnd[i] else ' '} {d0[i]:7.2f} {d1[j]:7.2f}{flag}")
