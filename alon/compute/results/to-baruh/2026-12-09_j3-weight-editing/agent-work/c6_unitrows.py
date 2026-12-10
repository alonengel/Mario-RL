"""Print the activation of chosen hidden units decision by decision (recomputed with the base weights) in an x window.
usage: c6_unitrows.py CALL X0 X1 u1,u2,... [ep,ep,...]"""
import sys

import numpy as np

sys.path.insert(0, "work")
from goomba import find_goombas  # noqa: E402

call, x0, x1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
us = [int(v) for v in sys.argv[4].split(",")]
eps = [int(v) for v in sys.argv[5].split(",")] if len(sys.argv) > 5 else None
w = dict(np.load("base.npz"))
d = w["9.weight"][1] - w["9.weight"][0]
t = np.load(f"log/calls/{call:03d}/trace.npz")
z = np.load(f"work/feat_{call:03d}.npz")
L = np.load(f"work/lab_{call:03d}.npz")
F, valid = z["feat"].astype(np.float32), z["valid"]
x, ep = t["x_before"], t["episode"]
H = np.maximum(F @ w["7.weight"][us].T + w["7.bias"][us], 0) * d[us]
dq0 = np.maximum(F @ w["7.weight"].T + w["7.bias"], 0) @ d + (w["9.bias"][1] - w["9.bias"][0])
print("contribution to Q1-Q0 of units " + " ".join(f"{u:6d}" for u in us))
for e in (eps if eps is not None else np.unique(ep)):
    m = np.flatnonzero((ep == e) & (x >= x0) & (x <= x1) & valid)
    for i in m:
        g = [round(c) for c in find_goombas(t["picture"][i])]
        print(f"  ep {e:2d} s{t['step'][i]:4d} x{x[i]:5d} {'J' if t['action'][i] else '.'}{'r' if t['random'][i] else ' '} baseQ1-Q0 {dq0[i]:+6.2f} top {L['top'][i]:3d} col {L['col'][i]:3d} | " +
              " ".join(f"{v:+6.2f}" for v in H[i]) + f" | goombas {g}")
    if len(m):
        print()
