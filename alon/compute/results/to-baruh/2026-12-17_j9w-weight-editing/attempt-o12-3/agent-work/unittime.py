"""Time course of selected hidden units in one episode: python unittime.py CALL EP S0 S1 u1 u2 ..."""
import sys

import numpy as np

NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
call, e, s0, s1 = (int(a) for a in sys.argv[1:5])
units = [int(a) for a in sys.argv[5:]]
t = np.load(f"<packet>/log/calls/{call:03d}/trace.npz")
m = (t["episode"] == e) & (t["step"] >= s0) & (t["step"] <= s1)
print("step    x act     qmax  | " + " ".join(f"{u:5d}" for u in units))
for i in np.flatnonzero(m):
    h = t["hidden"][i].astype(np.float32)
    print(f"{t['step'][i]:4d} {t['x_before'][i]:4d} {NAMES[t['action'][i]]:6s}{'*' if t['random'][i] else ' '}"
          f"{t['q'][i].max():6.1f} | " + " ".join(f"{h[u]:5.1f}" for u in units))
