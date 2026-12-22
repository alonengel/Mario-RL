"""At the top of the second staircase (pit ahead): what do the pit units and the Q values look like, decision by decision?
usage: a49.py CALL EP X0 X1"""
import sys
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call, epi, x0, x1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
t, r = load_trace(call)
idx = np.flatnonzero((t["episode"] == epi) & (t["x_before"] >= x0) & (t["x_before"] <= x1))
PIT = [482, 462, 263, 107, 238, 244, 353]
for i in idx:
    q = t["q"][i]; o = np.argsort(-q)[:4]
    p = t["picture"][i]; ms = np.argwhere(p == 3)
    pos = tuple(ms[0]) if len(ms) else None
    print(f"s{t['step'][i]} x{t['x_before'][i]} M{pos} act {ACT[t['action'][i]]}{'*' if t['random'][i] else ''} | top " + ", ".join(f"{ACT[k]} {q[k]:.1f}" for k in o)
          + " | pit units " + " ".join(f"{u}:{t['hidden'][i, u]:.1f}" for u in PIT) + f" | u0 {t['hidden'][i, 0]:.1f} u1 {t['hidden'][i, 1]:.1f}")
