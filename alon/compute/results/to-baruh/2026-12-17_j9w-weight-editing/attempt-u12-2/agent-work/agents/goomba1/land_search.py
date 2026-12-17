"""goomba1: for each hidden unit, how specific is it to 'on the ground after a wasted press, goomba close'
(LAND targets of all victims) vs protected R+A+B decisions (TG triggers, other jump starts, holds with non-A runner-up)?
For each unit: the per-activation R+A+B penalty c* needed to flip ALL targets where it is active (max need over targets),
and how many protected R+A+B decisions would flip at that c*. Statistics for understanding (no weights are set here)."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "work" / "agents" / "goomba1"
HASA = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ep, step, x, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
H = t["hidden"].astype(np.float32)
first = np.r_[True, ep[1:] != ep[:-1]]
prevA = np.r_[False, HASA[act[:-1]]] & ~first
greedy = q.argmax(1)
q2 = q.copy(); q2[:, 4] = -1e9
runner = q2.argmax(1)
margin = q[:, 4] - q2.max(1)


def rows(lst):
    return np.array([np.flatnonzero((ep == e) & (step == s))[0] for e, s in lst])


TARG = rows([(11, 35), (16, 46), (8, 41), (27, 41), (0, 44), (7, 30)])
TG = rows([(1, 40), (2, 61), (3, 28), (5, 51), (6, 52), (9, 41), (12, 43), (13, 37), (15, 33), (17, 41), (18, 29), (19, 36),
           (20, 50), (21, 53), (22, 41), (23, 33), (24, 36), (25, 30), (26, 61), (28, 27), (29, 35)])
print("targets greedy:", greedy[TARG], "margins:", np.round(margin[TARG], 2))
rab = np.flatnonzero((greedy == 4) & ~rnd)
excl = set(TARG.tolist())
prot = np.array([i for i in rab if i not in excl and (not prevA[i] or not HASA[runner[i]])])
print("protected R+A+B decisions (starts, or holds whose runner-up has no A):", len(prot), " of which TG:", len(set(TG) & set(prot)))
res = []
for h in range(512):
    a = H[TARG, h]
    if (a <= 0).any():
        continue
    cstar = (margin[TARG] / a).max()
    ap = H[prot, h]
    flips = (ap * cstar > margin[prot]).sum()
    res.append((flips, cstar, h))
res.sort()
print("units active at ALL 6 targets, sorted by protected flips at c* (c* = penalty per activation that flips all targets):")
for flips, cstar, h in res[:12]:
    print(f"  unit {h:3d}: c* {cstar:.3f}  protected flips {flips:4d}  target acts {np.round(H[TARG, h], 1)}")
# also allow 'most targets' (>=4 of 6) for specific units
res2 = []
for h in range(512):
    a = H[TARG, h]
    on = a > 0
    if on.sum() < 4:
        continue
    cstar = (margin[TARG][on] / a[on]).max()
    flips = (H[prot, h] * cstar > margin[prot]).sum()
    res2.append((flips, -on.sum(), cstar, h))
res2.sort()
print("units active at >=4 of 6 targets:")
for flips, non, cstar, h in res2[:10]:
    print(f"  unit {h:3d}: on at {-non} targets, c* {cstar:.3f}, protected flips {flips:4d}, target acts {np.round(H[TARG, h], 1)}")
