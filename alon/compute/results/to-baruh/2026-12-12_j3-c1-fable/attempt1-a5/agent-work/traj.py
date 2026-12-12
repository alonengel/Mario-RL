"""Print x, action, dq, mario row/col/air/score (+ unit contributions) for an episode window:
python work/traj.py CALL EP X0 X1 [units...]"""
import sys
import numpy as np
call, e, x0, x1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
units = [int(v) for v in sys.argv[5:]]
t = np.load(f"log/calls/{call}/trace.npz")
P = np.load(f"work/pos_{call}.npz")
w = dict(np.load(f"log/calls/{call}/weights.npz"))
d9 = w["9.weight"][1] - w["9.weight"][0]
ep, xb, q, act, rnd = t["episode"], t["x_before"], t["q"], t["action"], t["random"]
idx = np.flatnonzero(ep == e)
a = idx[np.argmax(xb[idx] >= x0)]
b = idx[xb[idx] <= x1][-1]
d = q[:, 1] - q[:, 0]
print("  idx    x  a     dq  row col pose score  " + " ".join(f"{u:5d}" for u in units))
for i in range(a, b + 1):
    print(f"{i:5d} {xb[i]:4d}  {act[i]}{'R' if rnd[i] else ' '} {d[i]:6.2f}  {P['row'][i]:3d} {P['col'][i]:3d}  {'air ' if P['air'][i] else 'walk'} {P['score'][i]:.2f}  "
          + " ".join(f"{float(t['hidden'][i, u]) * d9[u]:5.2f}" for u in units))
