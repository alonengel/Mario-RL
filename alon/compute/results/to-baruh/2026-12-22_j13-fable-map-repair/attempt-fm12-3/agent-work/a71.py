"""Decisions on the ground just before the second pit (x 1345..1366): Q values and the hand-made units.  usage: a71.py CALL X0 X1"""
import sys
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = int(sys.argv[1]); x0 = int(sys.argv[2]); x1 = int(sys.argv[3])
t, r = load_trace(call)
res = {e["episode"]: e for e in r["episodes"]}
H = t["hidden"]
for e in range(30):
    idx = np.flatnonzero((t["episode"] == e) & (t["x_before"] >= x0) & (t["x_before"] <= x1))
    for i in idx:
        p = t["picture"][i]; ms = np.argwhere(p == 3)
        if len(ms) == 0: continue
        mr, mc = ms[0]
        if mr != 10: continue
        pitc = np.flatnonzero((p[11] == 0) & (p[12] == 0))
        q = t["q"][i]; o = np.argsort(-q)[:4]
        print(f"ep {e:2d} max {res[e]['max_x']:4d} x{t['x_before'][i]} M col {mc} pit cols {list(pitc)} act {ACT[t['action'][i]]}{'*' if t['random'][i] else ''} | " + ", ".join(f"{ACT[k]} {q[k]:.1f}" for k in o)
              + f" | low {H[i, 0]:.2f} high {H[i, 1]:.2f} rise {H[i, 3]:.2f} pitveto {H[i, 4]:.2f} | u482 {H[i, 482]:.1f} u462 {H[i, 462]:.1f} u263 {H[i, 263]:.1f}")
