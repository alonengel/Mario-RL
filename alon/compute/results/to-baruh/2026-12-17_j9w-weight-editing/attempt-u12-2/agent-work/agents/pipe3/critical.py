"""Critical decisions in the gap: (1) after a takeoff (rising, since_ground 1..5) - hold A or release?
(2) descending before landing - press A (bad) or not?  For each, show margin (best A action - best non-A) and the
units with the largest contribution to that margin relative to the mean over the set."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
HASA = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ph = np.load(ROOT / "work" / "agents" / "pipe3" / "phases.npz")
w = dict(np.load(ROOT / "base.npz"))
W9, b9 = w["9.weight"], w["9.bias"]
ep, step, x, act, rnd, q = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["q"]
H = t["hidden"].astype(np.float32)
h, phase, sg, qa, qn = ph["h"], ph["phase"], ph["since_ground"], ph["qa"], ph["qn"]
gap = (x >= 630) & (x <= 721)
sel = np.flatnonzero(gap & (sg >= 1) & (sg <= 6) & np.isfinite(h) & (h >= 4))
print("ep step   x   h  sg phase act   qa-qn  Q[Rab]-Q[n] Q[Rab]-Q[Rb]  maxQ")
for i in sel:
    print(f"{ep[i]:2d} {step[i]:4d} {x[i]:4d} {h[i]:4.0f} {sg[i]:2d} {['gnd','rise','fall','flat'][phase[i]]:5s} {SHORT[act[i]]:4s}{'*' if rnd[i] else ' '} "
          f"{qa[i]-qn[i]:6.2f} {q[i,4]-q[i,0]:8.2f} {q[i,4]-q[i,3]:8.2f}  {q[i].max():6.1f}")
