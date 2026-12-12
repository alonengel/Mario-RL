"""Decisions in an x window pooled over episodes, with Mario pose: python work/ground.py CALL X0 X1 MODE [units...]
MODE: walk (only walk pose), air, all"""
import sys
import numpy as np
call, x0, x1, mode = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
units = [int(v) for v in sys.argv[5:]]
w = dict(np.load(f"log/calls/{call}/weights.npz"))
d9 = w["9.weight"][1] - w["9.weight"][0]
t = np.load(f"log/calls/{call}/trace.npz")
P = np.load(f"work/pos_{call}.npz")
Z = np.load(f"work/pit_{call}.npz")
ep, xb, q, act, rnd = t["episode"], t["x_before"], t["q"], t["action"], t["random"]
d = q[:, 1] - q[:, 0]
row, col, air, sc = P["row"], P["col"], P["air"], P["score"]
m = (xb >= x0) & (xb <= x1)
if mode == "walk":
    m &= ~air
elif mode == "air":
    m &= air
order = np.flatnonzero(m)
order = order[np.argsort(xb[order], kind="stable")]
H = t["hidden"]
print("  x   ep   idx pose a    dq  row col   s  gapL prev  " + " ".join(f"{u:5d}" for u in units))
for i in order:
    pa = "".join(str(v) for v in act[max(i - 4, 0):i]) if ep[max(i - 4, 0)] == ep[i] else "----"
    print(f"{xb[i]:4d} {ep[i]:3d} {i:5d} {'air ' if air[i] else 'walk'} {act[i]}{'R' if rnd[i] else ' '} {d[i]:6.2f} {row[i]:3d} {col[i]:3d} {sc[i]:.2f} {Z['left'][i]:3d} {pa:>5s}  "
          + " ".join(f"{float(H[i, u]) * d9[u]:5.2f}" for u in units))
