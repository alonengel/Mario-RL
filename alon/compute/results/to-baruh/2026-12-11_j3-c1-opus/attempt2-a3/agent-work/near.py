import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
t = dict(np.load(ROOT / "log/calls/000/trace.npz")); p = dict(np.load(ROOT / "work/pos_000.npz")); f = dict(np.load(ROOT / "work/feat_000.npz"))
F_, ok = f["feat"].reshape(-1, 64, 7, 7), f["ok"]
x, ep = t["x_before"], t["episode"]; q = t["q"].astype(float); dq = q[:, 1] - q[:, 0]
h = np.where(p["bottom"] >= 0, 72 - p["bottom"], 99)
S = lambda c: F_[:, 40, 6, c] + F_[:, 43, 6, c]
U = np.maximum(0, S(5) + S(6) - 2 * S(4) - 0.5)
pits = [(1104, 1136), (1376, 1424)]
for i in np.flatnonzero(ok & (h <= 3)):
    for p0, p1 in pits:
        dp = p0 - x[i]
        if 0 <= dp <= 41:
            prev = t["action"][i - 1] if ep[i - 1] == ep[i] else -1
            print(f"ep{ep[i]:2d} x{x[i]} dp{dp:3d} h{h[i]} prevA {prev} a {t['action'][i]} dq {dq[i]:+.2f} U {U[i]:.2f} -> {dq[i] - 3 * U[i]:+.2f}  S4 {S(4)[i]:.2f} S5 {S(5)[i]:.2f} S6 {S(6)[i]:.2f} col {p['left'][i]}")
