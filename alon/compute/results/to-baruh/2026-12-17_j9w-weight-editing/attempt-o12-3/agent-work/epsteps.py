"""Print decisions of one episode in a step range: python epsteps.py CALL EP S0 S1"""
import sys

import numpy as np

NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
call, e, s0, s1 = (int(a) for a in sys.argv[1:5])
t = np.load(f"<packet>/log/calls/{call:03d}/trace.npz")
m = (t["episode"] == e) & (t["step"] >= s0) & (t["step"] <= s1)
for i in np.flatnonzero(m):
    q = t["q"][i]
    o = np.argsort(-q)
    top = " ".join(f"{NAMES[a]}:{q[a]:.2f}" for a in o[:5])
    print(f"step {t['step'][i]:4d} x {t['x_before'][i]:4d} act {NAMES[t['action'][i]]:6s}{'*' if t['random'][i] else ' '} | {top}")
