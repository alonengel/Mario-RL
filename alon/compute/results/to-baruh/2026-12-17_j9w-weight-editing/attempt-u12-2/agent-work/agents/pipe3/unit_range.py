"""Print a unit's activation along an episode window with x, h, action: python unit_range.py EP S0 S1 UNIT [UNIT2..]"""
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
units = [int(u) for u in sys.argv[4:]]
m = np.flatnonzero((ep == e) & (step >= s0) & (step <= s1))
toks = []
for i in m:
    toks.append(f"{step[i]}:{x[i]}:{SHORT[act[i]]}{'*' if rnd[i] else ''}:" + "/".join(f"{H[i, u]:.0f}" for u in units))
for k in range(0, len(toks), 8):
    print("  " + "  ".join(toks[k:k + 8]))
