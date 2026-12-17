"""goomba1: units high at the landing decision (LAND, A held) and low at the next decision (LAND+1, where the network's
own A choice should start the real jump), and quiet at ground triggers. Statistics for understanding."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "work" / "agents" / "goomba1"
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ep, step, x, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
H = t["hidden"].astype(np.float32)


def rows(lst):
    return np.array([np.flatnonzero((ep == e) & (step == s))[0] for e, s in lst])


LAND = rows([(11, 35), (16, 46), (8, 41), (27, 41), (0, 44), (7, 30)])
NEXT = LAND + 1
TG = rows([(1, 40), (2, 61), (3, 28), (5, 51), (6, 52), (9, 41), (12, 43), (13, 37), (15, 33), (17, 41), (18, 29), (19, 36),
           (20, 50), (21, 53), (22, 41), (23, 33), (24, 36), (25, 30), (26, 61), (28, 27), (29, 35)])
margL = q[LAND, 4] - np.sort(q[LAND], 1)[:, -2]           # R+A+B margin at LAND (R+A+B greedy there)
q2 = q[NEXT].copy()
print("NEXT greedy:", q2.argmax(1), " R+A+B - R+B at NEXT:", np.round(q[NEXT, 4] - q[NEXT, 3], 2))
res = []
for h in range(512):
    a, b = H[LAND, h], H[NEXT, h]
    if (a <= 0).any():
        continue
    ratio = (b / a).max()                # worst-case fraction remaining at NEXT
    res.append((ratio, h))
res.sort()
print("unit | max(NEXT/LAND) | LAND acts | NEXT acts | TG max | active frac whole trace")
for r, h in res[:12]:
    print(f"{h:3d} | {r:.2f} | {np.round(H[LAND, h], 1)} | {np.round(H[NEXT, h], 1)} | {H[TG, h].max():5.1f} | {(H[:, h] > 0).mean():.3f}")
