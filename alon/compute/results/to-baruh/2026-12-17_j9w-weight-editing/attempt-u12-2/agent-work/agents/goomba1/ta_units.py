"""goomba1: search (by statistics, for understanding) for hidden units that fire when Mario is airborne with the goomba
at trigger distance (gap 60-90) but not when on ground at that distance and not when rising after a real jump (gap < 65).
Uses all decisions in x [190, 320] with locator info."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "work" / "agents" / "goomba1"
HASA = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ep, step, x, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
H = t["hidden"].astype(np.float32)
L = np.load(OUT / "loc.npz")
lab = np.load(OUT / "vlab.npy")
PX = 256 / 84.0
gap = np.where(L["g_l"] >= 0, L["g_l"] * PX + L["cam"] - (x + 13), np.nan)
bot = L["m_bot"]
air = (bot >= 0) & (bot < 70)
grd = bot >= 71
inr = (x >= 190) & (x <= 320)
A_far = inr & air & (gap >= 60) & (gap <= 92)          # airborne at trigger distance (any vertical dir)
G_far = inr & grd & (gap >= 60) & (gap <= 92)          # on ground at trigger distance
A_near = inr & air & (gap >= 0) & (gap < 60)           # airborne close (mostly rising/flying after real jump)
G_near = inr & grd & (gap >= 0) & (gap < 60)           # on ground close (failure states)
print("counts: A_far %d G_far %d A_near %d G_near %d" % (A_far.sum(), G_far.sum(), A_near.sum(), G_near.sum()))
for nm, m in [("A_far", A_far), ("G_far", G_far), ("A_near", A_near), ("G_near", G_near)]:
    dA = q[m][:, HASA].max(1) - q[m][:, ~HASA].max(1)
    print(f"  {nm}: mean dA {dA.mean():+.2f}, frac greedy A {HASA[act[m & ~rnd]].mean():.2f}, labels {dict(zip(*np.unique(lab[m], return_counts=True)))}")
units = np.flatnonzero((H[inr] > 0).mean(0) > 0)
sc = []
for h in units:
    a = H[A_far, h]
    others = np.concatenate([H[G_far, h], H[A_near, h]])
    sc.append((a.mean() - np.percentile(others, 90), h))
sc.sort(reverse=True)
print("\nunit | mean A_far G_far A_near G_near | p90 G_far A_near | frac>0 A_far G_far A_near | active frac in whole trace")
for s, h in sc[:15]:
    print(f"{h:3d} | {H[A_far, h].mean():6.2f} {H[G_far, h].mean():6.2f} {H[A_near, h].mean():6.2f} {H[G_near, h].mean():6.2f} | "
          f"{np.percentile(H[G_far, h], 90):6.2f} {np.percentile(H[A_near, h], 90):6.2f} | {(H[A_far, h] > 0).mean():.2f} {(H[G_far, h] > 0).mean():.2f} {(H[A_near, h] > 0).mean():.2f} | {(H[:, h] > 0).mean():.3f}")
np.savez(OUT / "groups.npz", A_far=A_far, G_far=G_far, A_near=A_near, G_near=G_near, gap=gap)
