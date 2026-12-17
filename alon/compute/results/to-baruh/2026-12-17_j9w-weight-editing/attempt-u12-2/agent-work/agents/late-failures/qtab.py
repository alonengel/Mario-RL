"""Print full Q table for an episode range: python qtab.py EP FROM TO
columns: step x dx act(*=random) maxQ  then Q[a]-maxQ for all 12 actions"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ep, step, x, act, rnd, q = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["q"]
e, s0, s1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
m = np.flatnonzero((ep == e) & (step >= s0) & (step <= s1))
print("step    x  dx  act     maxQ | " + " ".join(f"{s:>6s}" for s in SHORT))
for i in m:
    dx = x[i + 1] - x[i] if i + 1 < len(x) and ep[i + 1] == e else 0
    mq = q[i].max()
    print(f"{step[i]:4d} {x[i]:5d} {dx:3d} {SHORT[act[i]]:>4s}{'*' if rnd[i] else ' '} {mq:7.2f} | " +
          " ".join(f"{q[i][a] - mq:6.2f}" for a in range(12)))
