"""Evaluate a hand-designed detector U = ReLU(sum_i w_i * feat_i + b) on recorded states of a call.
Shows U by pit distance, where U fires away from pits, and how dq' = dq + d*U changes the recorded decisions.
usage: check_unit.py CALL k bias d
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
call = int(sys.argv[1])
k, b, dd = float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz"))
p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz"))
f = dict(np.load(ROOT / "work" / f"feat_{call:03d}.npz"))
F_, ok = f["feat"].reshape(-1, 64, 7, 7), f["ok"]
x, a, ep, rnd = t["x_before"], t["action"], t["episode"], t["random"]
q = t["q"].astype(float); dq = q[:, 1] - q[:, 0]
h = np.where(p["bottom"] >= 0, 72 - p["bottom"], 99)
S = lambda col: F_[:, 40, 6, col] + F_[:, 43, 6, col]
U = np.maximum(0, S(5) + S(6) - k * S(4) + b)
U[~ok] = np.nan
pits = [(1104, 1136), (1376, 1424), (2448, 2480)]
def pit_dist(xx):
    ds = [p0 - xx for p0, p1 in pits if p0 - xx >= -40]
    return min(ds) if ds else 9999
dp = np.array([pit_dist(v) for v in x])
print(f"U = ReLU(S5 + S6 - {k}*S4 + {b}),  d = {dd}")
for b0 in range(-14, 111, 7):
    s = np.flatnonzero(ok & (dp >= b0) & (dp < b0 + 7))
    if len(s) == 0:
        continue
    g = s[h[s] <= 3]
    newg = dq[g] + dd * U[g]
    print(f"dp {b0:4d}..{b0 + 6:4d}: U min {U[s].min():.2f} med {np.median(U[s]):.2f} max {U[s].max():.2f} | ground n={len(g):2d} "
          f"J now {np.mean(dq[g] > 0) if len(g) else 0:.2f} -> {np.mean(newg > 0) if len(g) else 0:.2f}")
away = ok & (dp > 110)
print(f"\naway from pits: n={away.sum()} U>0 in {np.mean(U[away] > 0):.4f}, U>0.3 in {np.mean(U[away] > 0.3):.4f}, max {np.nanmax(U[away]):.2f}")
hot = np.flatnonzero(away & (U > 0.1))
if len(hot):
    print("  where (x: U):", " ".join(f"{x[i]}:{U[i]:.2f}" for i in hot[:40]))
flip = ok & (dq > 0) & (dq + dd * U <= 0)
print(f"\ndecisions flipped J->0 on recorded states: {flip.sum()} (of {ok.sum()}); by x:")
print("  ", " ".join(f"e{ep[i]}:{x[i]}(h{h[i]},dq{dq[i]:+.1f})" for i in np.flatnonzero(flip)))
