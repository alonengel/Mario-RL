"""Track selected hidden units along an episode range:
python trackunits.py EP FROM TO [units comma list]"""
import sys

import numpy as np

from common import load, SHORT

d = load()
ep, step, x, q, act, rnd, H, dx = d["ep"], d["step"], d["x"], d["q"], d["act"], d["rnd"], d["H"], d["dx"]
e, s0, s1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
units = [int(u) for u in sys.argv[4].split(",")] if len(sys.argv) > 4 else [349, 367, 322, 432, 379, 463, 137, 129, 189, 244]
m = np.flatnonzero((ep == e) & (step >= s0) & (step <= s1))
print("step    x  dx  act    maxQ  Rab-Lab Rab-a | " + " ".join(f"{u:5d}" for u in units))
for i in m:
    print(f"{step[i]:4d} {x[i]:5d} {dx[i]:3d} {SHORT[act[i]]:>4s}{'*' if rnd[i] else ' '} {q[i].max():6.1f} {q[i][4]-q[i][9]:7.2f} {q[i][4]-q[i][5]:6.2f} | " +
          " ".join(f"{H[i, u]:5.1f}" for u in units))
