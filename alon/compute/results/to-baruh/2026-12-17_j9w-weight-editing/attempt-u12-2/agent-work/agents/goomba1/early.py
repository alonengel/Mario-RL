"""goomba1: early jumps (A pressed after no-A while on ground, x in [90, 232]) vs goomba trigger (TG).
Prints the early-jump decisions with margins, then units that are active at early jumps but not at TG / RISE."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "work" / "agents" / "goomba1"
NAMES = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
HASA = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ep, step, x, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
H = t["hidden"].astype(np.float32)
w = dict(np.load(ROOT / "base.npz"))
W9 = w["9.weight"]
L = np.load(OUT / "loc.npz")
bot = L["m_bot"]
G = np.load(OUT / "groups.npz")
gap = G["gap"]
first = np.r_[True, ep[1:] != ep[:-1]]
prevA = np.r_[False, HASA[act[:-1]]] & ~first
ground = bot >= 71
dA = q[:, HASA].max(1) - q[:, ~HASA].max(1)
early = (x >= 90) & (x <= 232) & ground & ~first
EJ = early & HASA[act] & ~prevA & ~rnd          # network-chosen early jump starts
EN = early & ~HASA[act] & ~prevA & ~rnd          # ground decisions without A (A not held before)
print("early ground decisions with A released before: jump", EJ.sum(), " no-jump", EN.sum())
print("early jump starts:")
for i in np.flatnonzero(EJ):
    print(f"  ep {ep[i]:2d} s{step[i]:3d} x{x[i]:4d} act {NAMES[act[i]]:>3s} dA {dA[i]:+5.2f} Rab-Rb {q[i][4] - q[i][3]:+5.2f}")
print("dA distribution for early no-jump ground decisions: p10 %.2f p50 %.2f p90 %.2f max %.2f" % tuple(np.percentile(dA[EN], [10, 50, 90, 100])))
TG = np.zeros(len(ep), bool)
for e, s in [(1, 40), (2, 61), (3, 28), (5, 51), (6, 52), (9, 41), (12, 43), (13, 37), (15, 33), (17, 41), (18, 29), (19, 36),
             (20, 50), (21, 53), (22, 41), (23, 33), (24, 36), (25, 30), (26, 61), (28, 27), (29, 35)]:
    TG[np.flatnonzero((ep == e) & (step == s))[0]] = True
mE, mT = H[EJ].mean(0), H[TG].mean(0)
fE, fT = (H[EJ] > 0).mean(0), (H[TG] > 0).mean(0)
c = H[EJ] * (W9[4] - W9[3])
print("\nunits by mean contribution to Rab-Rb at early jumps (unit: contrib EJ | mean act EJ TG | frac>0 EJ TG):")
for h in np.argsort(-c.mean(0))[:12]:
    print(f"  {h:3d}: {c[:, h].mean():+5.2f} | {mE[h]:6.2f} {mT[h]:6.2f} | {fE[h]:.2f} {fT[h]:.2f}")
sc = mE - np.maximum(mT, 0) * 3
print("\nunits active at early jumps but not at TG:")
for h in np.argsort(-sc)[:10]:
    print(f"  {h:3d}: EJ mean {mE[h]:6.2f} frac {fE[h]:.2f} | TG mean {mT[h]:6.2f} frac {fT[h]:.2f} | EN mean {H[EN, h].mean():6.2f} | W9 Rab-Rb {W9[4, h] - W9[3, h]:+.3f}")
