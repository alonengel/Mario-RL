"""Statistics of every hidden unit's pre-activation (s2 network) over the design sets:
WANT (ground, pit edge 0..15 px ahead), AIR (air, 0..30 ahead), G far (ground, 30..130 ahead), ELSE (all other recorded
states with x < 950 or 1150 <= x < 1320 or x > 1440). Lists units by WANT p10 minus the max of the others' p95."""
from pathlib import Path

import numpy as np

from common import feats, net, pre, trace

HERE = Path(__file__).resolve().parent
w = net("s2")
D = np.load(HERE / "data.npz")
Zs = {c: pre(w, feats(c)[0]) for c in (0, 1, 2)}
Z = np.stack([Zs[c][i] for c, i in zip(D["call"], D["tidx"])])
x, feet = D["x"], D["feet"]
ahead = np.where(x < 1140, 1104 - x, 1376 - x)
G = (feet >= 71) & (feet <= 73)
A = feet <= 68
WANT = G & (ahead > 0) & (ahead <= 15)
AIR = A & (ahead > 0) & (ahead <= 30)
GFAR = G & (ahead > 30) & (ahead <= 130)
allZ = np.concatenate([Zs[c] for c in (0, 1, 2)])
allX = np.concatenate([trace(c)["x_before"] for c in (0, 1, 2)])
ELSE = (allX < 950) | ((allX >= 1150) & (allX < 1320)) | (allX > 1440)
rows = []
for u in range(512):
    wv = Z[WANT, u]
    o = max(np.percentile(Z[AIR, u], 95), np.percentile(Z[GFAR, u], 95), np.percentile(allZ[ELSE, u], 99))
    rows.append((np.percentile(wv, 10) - o, u, np.percentile(wv, 10), np.median(wv), np.percentile(Z[AIR, u], 95),
                 np.percentile(Z[GFAR, u], 95), np.percentile(allZ[ELSE, u], 99)))
rows.sort(reverse=True)
print("unit  sep | WANT p10 med | AIR p95 | GFAR p95 | ELSE p99")
for r in rows[:15]:
    print(f"{r[1]:4d} {r[0]:6.2f} | {r[2]:6.2f} {r[3]:6.2f} | {r[4]:6.2f} | {r[5]:6.2f} | {r[6]:6.2f}")
# also: units high in AIR but low in WANT (air-near-pit detectors)
rows2 = []
for u in range(512):
    rows2.append((np.percentile(Z[AIR, u], 10) - np.percentile(Z[WANT, u], 90), u, np.percentile(Z[AIR, u], 10),
                  np.percentile(Z[WANT, u], 90)))
rows2.sort(reverse=True)
print("units AIR p10 - WANT p90 (air-vs-ground near the edge):")
for r in rows2[:10]:
    print(f"{r[1]:4d} {r[0]:6.2f} AIR p10 {r[2]:6.2f} WANT p90 {r[3]:6.2f}")
