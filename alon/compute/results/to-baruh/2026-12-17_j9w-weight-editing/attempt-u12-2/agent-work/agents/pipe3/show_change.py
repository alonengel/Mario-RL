"""Show base vs edited greedy actions (from the last offline.py run) for an episode window.
python show_change.py EP S0 S1"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
o = np.load(ROOT / "work" / "agents" / "pipe3" / "offline_last.npz")
ph = np.load(ROOT / "work" / "agents" / "pipe3" / "phases.npz")
ep, step, x, act, rnd = t["episode"], t["step"], t["x_before"], t["action"], t["random"]
g0, g1, q0, q1 = o["g0"], o["g1"], o["q0"], o["q1"]
e, s0, s1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
m = np.flatnonzero((ep == e) & (step >= s0) & (step <= s1))
toks = []
for i in m:
    mark = "" if g0[i] == g1[i] else f"->{SHORT[g1[i]]}"
    toks.append(f"{step[i]}:{x[i]}:{SHORT[act[i]]}{'*' if rnd[i] else ''}{mark}")
for k in range(0, len(toks), 10):
    print("  " + "  ".join(toks[k:k + 10]))
