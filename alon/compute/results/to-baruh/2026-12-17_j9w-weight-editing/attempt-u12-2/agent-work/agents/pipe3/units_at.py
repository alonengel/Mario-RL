"""Activations of chosen units at chosen states: python units_at.py U1,U2,.. EP:STEP,EP:STEP,..."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ph = np.load(ROOT / "work" / "agents" / "pipe3" / "phases.npz")
ep, step, x, act, q = t["episode"], t["step"], t["x_before"], t["action"], t["q"]
H = t["hidden"].astype(np.float32)
units = [int(u) for u in sys.argv[1].split(",")]
print("  ep step    x    h act  | " + " ".join(f"{u:6d}" for u in units) + " | maxQ")
for tok in sys.argv[2].split(","):
    e, s = [int(v) for v in tok.split(":")]
    i = np.flatnonzero((ep == e) & (step == s))[0]
    print(f"  {e:2d} {s:4d} {x[i]:4d} {ph['h'][i]:4.0f} {SHORT[act[i]]:4s} | " + " ".join(f"{H[i, u]:6.1f}" for u in units) + f" | {q[i].max():6.1f}")
