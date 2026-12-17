"""Units specific to 'standing at the base of pipe 3' (x 717..723, on ground) vs other situations.
Also prints Q gaps between R+A (2), R+A+B (4) and the chosen action at the pipe base."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ph = np.load(ROOT / "work" / "agents" / "pipe3" / "phases.npz")
w = dict(np.load(ROOT / "base.npz"))
W9, b9 = w["9.weight"], w["9.bias"]
x, ep, step, act, rnd, q = t["x_before"], t["episode"], t["step"], t["action"], t["random"], t["q"]
H = t["hidden"].astype(np.float32)
h = ph["h"]
BASE3 = (x >= 717) & (x <= 723) & (h < 4)
BASE4 = (x >= 893) & (x <= 899)
TOP2 = (x >= 609) & (x <= 614)
BASE2 = (x >= 590) & (x <= 595)
GAPG = (x >= 645) & (x <= 712) & (h < 4)
normal = q.max(1) > 40
print("counts: BASE3", BASE3.sum(), "BASE4", BASE4.sum(), "TOP2", TOP2.sum(), "BASE2", BASE2.sum(), "GAPG", GAPG.sum(), "normal", normal.sum())
greedy = ~rnd
for name, m in (("BASE3", BASE3), ("BASE4", BASE4), ("TOP2", TOP2), ("BASE2", BASE2)):
    mm = m & greedy
    hist = np.bincount(act[mm], minlength=12)
    print(f"{name}: greedy action counts:", {SHORT[k]: int(hist[k]) for k in np.argsort(-hist)[:6] if hist[k]})
    print(f"   mean Q[best]-Q[Ra] {np.mean(q[mm].max(1) - q[mm, 2]):.2f}  Q[best]-Q[Rab] {np.mean(q[mm].max(1) - q[mm, 4]):.2f} "
          f" P(Ra within 1.0) {np.mean(q[mm].max(1) - q[mm, 2] < 1.0):.2f}")
act_any = (H > 0).any(0)
rows = []
for u in np.flatnonzero(act_any):
    rows.append((u, H[BASE3, u].mean(), H[BASE4, u].mean(), H[TOP2, u].mean(), H[BASE2, u].mean(), H[GAPG, u].mean(),
                 H[normal, u].mean(), (H[normal, u] > 0).mean(), W9[2, u] - W9[9, u], W9[2, u] - W9[5, u]))
rows = np.array(rows)
order = np.argsort(-(rows[:, 1] - 3 * rows[:, 6]))
print(" unit  BASE3  BASE4   TOP2  BASE2   GAPG  normal fracN | W9 Ra-Lab  Ra-a")
for k in order[:20]:
    r = rows[k]
    print(f" {int(r[0]):4d} {r[1]:6.2f} {r[2]:6.2f} {r[3]:6.2f} {r[4]:6.2f} {r[5]:6.2f} {r[6]:6.2f} {r[7]:5.2f} | {r[8]:7.3f} {r[9]:7.3f}")
