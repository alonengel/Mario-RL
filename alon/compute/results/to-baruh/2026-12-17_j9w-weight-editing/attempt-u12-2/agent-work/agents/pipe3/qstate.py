"""Print Q of all actions for given (ep, step) states and the margin of R+A+B to the best.
python qstate.py EP S0 S1"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
y = np.load(ROOT / "work" / "agents" / "pipe3" / "marioy.npz")
ep, step, x, act, rnd, q = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["q"]
e, s0, s1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
m = np.flatnonzero((ep == e) & (step >= s0) & (step <= s1))
print("step    x  act  h   | " + " ".join(f"{s:>6s}" for s in SHORT) + " | Rab-best(other)")
for i in m:
    qq = q[i]
    best_other = np.max(np.delete(qq, 4))
    hh = y["height"][i]
    print(f"{step[i]:4d} {x[i]:4d} {SHORT[act[i]]:4s}{'*' if rnd[i] else ' '}{hh:4.0f} | " + " ".join(f"{v - qq.max():6.2f}" for v in qq)
          + f" | {qq[4] - best_other:6.2f}   max {qq.max():6.1f}")
