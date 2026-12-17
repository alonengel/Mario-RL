"""Which hidden units distinguish 'rising after takeoff' from 'descending' and 'on ground' in the pipe-2/3 gap?
Uses picture-based phases. Prints per-unit mean activations and W9 contributions to Q[Rab]-Q[n], Q[Rab]-Q[Rb]."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
HASA = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ph = np.load(ROOT / "work" / "agents" / "pipe3" / "phases.npz")
fa = np.load(ROOT / "work" / "agents" / "pipe3" / "firstpass.npy")
w = dict(np.load(ROOT / "base.npz"))
W9, b9 = w["9.weight"], w["9.bias"]
ep, step, x, act, rnd, q = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["q"]
H = t["hidden"].astype(np.float32)
h, phase, sg = ph["h"], ph["phase"], ph["since_ground"]
gap = (x >= 640) & (x <= 722)
R = gap & (phase == 1) & (sg <= 4) & (h < 70)
D = gap & (phase == 2) & (h < 70)
G = gap & (h < 4) & (x < 715)
Rall = (phase == 1) & (sg <= 4) & (h < 70)  # rising after takeoff anywhere
Dall = (phase == 2) & (h < 70)
print("counts: R", R.sum(), "D", D.sum(), "G", G.sum(), " Rall", Rall.sum(), "Dall", Dall.sum())
active = np.flatnonzero((H > 0).any(0))
dRn = W9[4] - W9[0]
dRb = W9[4] - W9[3]
dRu = W9[4] - W9[11]
rows = []
for u in active:
    rows.append((u, H[R, u].mean(), H[D, u].mean(), H[G, u].mean(), H[Rall, u].mean(), H[Dall, u].mean(), H[:, u].mean(),
                 (H[:, u] > 0).mean(), dRn[u], dRb[u], dRu[u]))
rows = np.array(rows)
# contribution difference R vs D to Q[Rab]-Q[n]
contrib = (rows[:, 1] - rows[:, 2]) * rows[:, 8]
order = np.argsort(-np.abs(contrib))
print(" unit   R(gap)  D(gap)  G(gap)  Rall    Dall    all   frac | W9 Rab-n  Rab-Rb  Rab-u | (R-D)*(Rab-n)")
for k in order[:30]:
    r = rows[k]
    print(f" {int(r[0]):4d} {r[1]:7.2f} {r[2]:7.2f} {r[3]:7.2f} {r[4]:7.2f} {r[5]:7.2f} {r[6]:6.2f} {r[7]:5.2f} | {r[8]:7.3f} {r[9]:7.3f} {r[10]:7.3f} | {contrib[k]:7.2f}")
# Q decomposition: mean of Q[Rab]-Q[n] in R and D
for lab, m in (("R", R), ("D", D), ("G", G)):
    d = q[m, 4] - q[m, 0]
    print(f"{lab}: mean Q[Rab]-Q[n] = {d.mean():.2f}, Q[Rab]-Q[Rb] = {(q[m, 4] - q[m, 3]).mean():.2f}, greedy holds A {HASA[act[m & ~rnd]].mean():.2f}")
