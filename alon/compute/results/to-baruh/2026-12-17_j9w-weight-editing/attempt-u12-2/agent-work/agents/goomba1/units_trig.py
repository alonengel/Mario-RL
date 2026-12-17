"""goomba1: per-hidden-unit contributions to the A-vs-noA decision at goomba-1 trigger decisions.
Groups: TG = trigger decisions on ground (survivors), TA = trigger decisions in air (victims, network-chosen),
LAND = first ground decision after a wasted press (victims), RISE = decision after a real jump (survivors, air4 rising).
Contribution of unit h to Q[a]-Q[b] = hidden[h]*(W9[a,h]-W9[b,h])."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "work" / "agents" / "goomba1"
NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ep, step, x, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
H = t["hidden"].astype(np.float32)
w = dict(np.load(ROOT / "base.npz"))
W9, b9 = w["9.weight"], w["9.bias"]


def row(e, s):
    return int(np.flatnonzero((ep == e) & (step == s))[0])


TG = [row(e, s) for e, s in [(1, 40), (2, 61), (3, 28), (5, 51), (6, 52), (9, 41), (12, 43), (13, 37), (15, 33), (17, 41),
                             (18, 29), (19, 36), (20, 50), (21, 53), (22, 41), (23, 33), (24, 36), (25, 30), (26, 61), (28, 27), (29, 35)]]
TA = [row(e, s) for e, s in [(0, 42), (8, 38), (11, 34), (16, 45), (27, 38)]]
LAND = [row(e, s) for e, s in [(0, 44), (8, 41), (11, 35), (16, 46), (27, 41), (7, 30)]]
RISE = [r + 1 for r in TG]
groups = {"TG": TG, "TA": TA, "LAND": LAND, "RISE": RISE}
for g, idx in groups.items():
    idx = np.array(idx)
    print(f"{g}: n={len(idx)} Q[Rab]-Q[Rb] mean {np.mean(q[idx, 4] - q[idx, 3]):+.2f}  Q[Ra]-Q[Rb] {np.mean(q[idx, 2] - q[idx, 3]):+.2f}"
          f"  Qmax {q[idx].max(1).mean():.1f}  actions {[NAMES[a] for a in act[idx]]}")
# unit-level: mean activation per group, and contribution to Rab-Rb and Ra-Rb
d_ab = W9[4] - W9[3]
d_a = W9[2] - W9[3]
mean = {g: H[np.array(idx)].mean(0) for g, idx in groups.items()}
act_frac = {g: (H[np.array(idx)] > 0).mean(0) for g, idx in groups.items()}
units = np.flatnonzero(np.max(np.stack([mean[g] for g in groups]), 0) > 0)
print("\nunits active in any group:", len(units))
print("unit | mean act TG TA LAND RISE | frac>0 TG TA LAND RISE | W9 Rab-Rb  Ra-Rb | contrib(Rab-Rb) TG TA LAND RISE")
order = units[np.argsort(-np.abs((mean["TA"][units] - mean["TG"][units]) * d_ab[units]))]
for h in order[:30]:
    print(f"{h:3d} | {mean['TG'][h]:6.2f} {mean['TA'][h]:6.2f} {mean['LAND'][h]:6.2f} {mean['RISE'][h]:6.2f} | "
          f"{act_frac['TG'][h]:.2f} {act_frac['TA'][h]:.2f} {act_frac['LAND'][h]:.2f} {act_frac['RISE'][h]:.2f} | {d_ab[h]:+.3f} {d_a[h]:+.3f} | "
          f"{mean['TG'][h] * d_ab[h]:+6.2f} {mean['TA'][h] * d_ab[h]:+6.2f} {mean['LAND'][h] * d_ab[h]:+6.2f} {mean['RISE'][h] * d_ab[h]:+6.2f}")
print("bias part Rab-Rb: %.3f, Ra-Rb: %.3f" % (b9[4] - b9[3], b9[2] - b9[3]))
