"""Time course of selected hidden units with x, h, action:  python unit_course.py EP S0 S1 U1,U2,..."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ph = np.load(ROOT / "work" / "agents" / "pipe3" / "phases.npz")
ep, step, x, act, rnd, q = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["q"]
H = t["hidden"].astype(np.float32)
e, s0, s1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
units = [int(u) for u in sys.argv[4].split(",")]
m = np.flatnonzero((ep == e) & (step >= s0) & (step <= s1))
print("step    x    h  act  | " + " ".join(f"{u:6d}" for u in units) + " | Rab-n  qa-qn")
for i in m:
    print(f"{step[i]:4d} {x[i]:4d} {ph['h'][i]:4.0f} {SHORT[act[i]]:4s}{'*' if rnd[i] else ' '}| " + " ".join(f"{H[i, u]:6.1f}" for u in units)
          + f" | {q[i, 4] - q[i, 0]:6.2f} {ph['qa'][i] - ph['qn'][i]:6.2f}")
