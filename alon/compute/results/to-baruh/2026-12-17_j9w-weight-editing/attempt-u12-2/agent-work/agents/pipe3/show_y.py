"""Print x, action, estimated Mario height for an episode window: python show_y.py EP FROM TO"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
y = np.load(ROOT / "work" / "agents" / "pipe3" / "marioy.npz")
ep, step, x, act, rnd, q = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["q"]
e, s0, s1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
m = np.flatnonzero((ep == e) & (step >= s0) & (step <= s1))
for i in m:
    print(f"step {step[i]:4d} x {x[i]:4d} {SHORT[act[i]]:4s}{'*' if rnd[i] else ' '} cam {y['cam'][i]:7.1f} mcol {y['mcol'][i]:5.1f} "
          f"head {y['head'][i]:5.1f} h {y['height'][i]:6.1f}  maxQ {q[i].max():6.1f}")
