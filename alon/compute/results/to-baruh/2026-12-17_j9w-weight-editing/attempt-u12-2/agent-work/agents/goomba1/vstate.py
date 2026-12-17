"""goomba1: vertical state labels from the locator (x in [100, 430]) and units that separate descending from rising.
vy = feet row now - feet row at previous decision (positive = moved down). States:
 G (feet>=71 now and previous), LAND (feet>=71 now, previous airborne), DESC (air, vy>0), RISE (air, vy<0), APEX (air, vy==0).
Prints per-unit mean activation by state and a rank-based separation score DESC vs RISE (AUC)."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "work" / "agents" / "goomba1"
NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
HASA = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ep, step, x, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
H = t["hidden"].astype(np.float32)
L = np.load(OUT / "loc.npz")
bot = L["m_bot"]
N = len(ep)
lab = np.array([""] * N, dtype=object)
first = np.r_[True, ep[1:] != ep[:-1]]
for i in range(N):
    if first[i] or not (100 <= x[i] <= 430) or bot[i] < 0 or bot[i - 1] < 0 or ep[i - 1] != ep[i]:
        continue
    vy = bot[i] - bot[i - 1]
    if bot[i] >= 71:
        lab[i] = "G" if bot[i - 1] >= 71 else "LAND"
    else:
        lab[i] = "DESC" if vy > 0 else ("RISE" if vy < 0 else "APEX")
np.save(OUT / "vlab.npy", lab.astype(str))
for s in ["G", "LAND", "DESC", "RISE", "APEX"]:
    m = lab == s
    g = m & ~rnd
    hA = HASA[act[g]].mean()
    print(f"{s:5s} n={m.sum():4d}  greedy A-fraction {hA:.2f}  mean dA {np.mean(q[m][:, HASA].max(1) - q[m][:, ~HASA].max(1)):+.2f}")


def auc(a, b):
    # P(a > b) + 0.5 P(a == b)
    allv = np.concatenate([a, b])
    r = allv.argsort().argsort().astype(float)
    # average ranks for ties
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    r = (sums / cnt)[inv]
    ra = r[: len(a)].sum()
    return (ra - len(a) * (len(a) - 1) / 2) / (len(a) * len(b))


D, Rr, G = lab == "DESC", lab == "RISE", lab == "G"
act_units = np.flatnonzero((H[D | Rr | G] > 0).mean(0) > 0.02)
rows = []
for h in act_units:
    rows.append((auc(H[D, h], H[Rr, h]), h))
rows.sort()
print("\nunits most DESC-specific (AUC DESC>RISE high) and RISE-specific (low):")
print("unit  AUC(D>R)  mean G LAND DESC RISE APEX   frac>0 G DESC RISE")
for a_, h in rows[-12:][::-1] + rows[:8]:
    mm = [H[lab == s, h].mean() for s in ["G", "LAND", "DESC", "RISE", "APEX"]]
    ff = [(H[lab == s, h] > 0).mean() for s in ["G", "DESC", "RISE"]]
    print(f"{h:4d}  {a_:.3f}   " + " ".join(f"{v:6.2f}" for v in mm) + "   " + " ".join(f"{v:.2f}" for v in ff))
