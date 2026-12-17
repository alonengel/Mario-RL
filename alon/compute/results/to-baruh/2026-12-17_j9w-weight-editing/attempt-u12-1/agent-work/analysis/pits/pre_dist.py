"""Distribution of a unit's exact pre-activation (cache, both calls) by zone, to place a threshold.
Zones: P1APEX (x 1040-1110, airborne feet <= 50), P1EDGE (x 1080-1115 at ground level), P2EDGE (x 1340-1400),
P2OUT (1262-1340), and OUTSIDE = every row with x < 990, 1150 <= x < 1262 or x >= 1430 (all modes).
Prints quantiles and the top OUTSIDE rows. Usage: python pre_dist.py U"""
import sys
import numpy as np
from pitlib import load, HERE, SHORT

u = int(sys.argv[1])
P, X, RB, INFO = [], [], [], []
for call in (0, 1):
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    rows = c["rows"]
    P.append(c["pre"][:, u])
    X.append(tr["x_before"][rows])
    RB.append(z["mario_row_bottom"][rows])
    INFO += [(call, tr["episode"][i], tr["step"][i], SHORT[tr["action"][i]]) for i in rows]
P, X, RB = (np.concatenate(a) for a in (P, X, RB))
zones = {"P1APEX": (X >= 1040) & (X <= 1110) & (RB >= 0) & (RB <= 50),
         "P1EDGE": (X >= 1080) & (X <= 1115) & (RB >= 70) & (RB <= 74),
         "P2OUT": (X >= 1262) & (X < 1340), "P2EDGE": (X >= 1340) & (X < 1400),
         "OUTSIDE": (X < 990) | ((X >= 1150) & (X < 1262)) | (X >= 1430)}
for k, m in zones.items():
    v = P[m]
    print(f"{k:8s} n {m.sum():6d}  q50 {np.median(v):6.2f} q90 {np.percentile(v, 90):6.2f} q99 {np.percentile(v, 99):6.2f} "
          f"max {v.max():6.2f}  >14: {(v > 14).sum():4d} >15: {(v > 15).sum():4d} >16: {(v > 16).sum():4d} >16.5: {(v > 16.5).sum():4d}")
o = np.flatnonzero(zones["OUTSIDE"])
top = o[np.argsort(-P[o])[:12]]
print("top OUTSIDE rows:")
for i in top:
    print(f"  c{INFO[i][0]} ep{INFO[i][1]} s{INFO[i][2]} x {X[i]} feet {RB[i]} act {INFO[i][3]} pre {P[i]:.2f}")
for k in ("P2EDGE", "P1APEX"):
    o = np.flatnonzero(zones[k] & (P > 15))
    print(f"{k} rows with pre > 15:", " ".join(f"c{INFO[i][0]}e{INFO[i][1]}s{INFO[i][2]}:{P[i]:.1f}" for i in o))
