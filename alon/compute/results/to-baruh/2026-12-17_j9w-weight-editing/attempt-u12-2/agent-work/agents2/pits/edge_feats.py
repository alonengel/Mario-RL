"""Search (statistics only) for conv features that are high when Mario stands on the ground with a pit edge
0..15 px ahead (WANT) and low (a) in the air with the edge 0..30 px ahead, (b) on the ground with the edge
30..100 px ahead, (c) anywhere else in the level (all recorded states of all calls, x<950 or 1150<=x<1320 or x>1440).
Reports, per feature, the WANT p10 / min and the p99 / max of each 'don't' set."""
from pathlib import Path

import numpy as np

from common import feats, trace

HERE = Path(__file__).resolve().parent
D = np.load(HERE / "data.npz")
Fs = {c: feats(c)[0] for c in (0, 1, 2)}
F = np.stack([Fs[c][i] for c, i in zip(D["call"], D["tidx"])])
x, feet = D["x"], D["feet"]
ahead = np.where(x < 1140, 1104 - x, 1376 - x)
G = (feet >= 71) & (feet <= 73)
A = feet <= 68
WANT = G & (ahead > 0) & (ahead <= 15)
AIR = A & (ahead > 0) & (ahead <= 30)
GFAR = G & (ahead > 30) & (ahead <= 100)
allF = np.concatenate([Fs[c] for c in (0, 1, 2)])
allX = np.concatenate([trace(c)["x_before"] for c in (0, 1, 2)])
ELSE = (allX < 950) | ((allX >= 1150) & (allX < 1320)) | (allX > 1440)
print("WANT", WANT.sum(), "AIR", AIR.sum(), "GFAR", GFAR.sum(), "ELSE", ELSE.sum())
rows = []
for f in range(3136):
    w = F[WANT, f]
    if w.min() <= 0.05:
        continue
    a = F[AIR, f]
    g = F[GFAR, f]
    e = allF[ELSE, f]
    rows.append((w.min() - max(a.max(), np.percentile(g, 95), np.percentile(e, 99.5)), f, w.min(), np.percentile(w, 50),
                 a.max(), np.percentile(g, 95), np.percentile(e, 99.5), e.max(), (e > w.min()).mean()))
rows.sort(reverse=True)
print("feature           WANT min  med | AIR max | GFAR p95 | ELSE p99.5 max frac>WANTmin")
for r in rows[:25]:
    f = r[1]
    print(f"f{f:4d}(c{f // 49:2d} r{(f % 49) // 7} c{f % 7})  {r[2]:5.2f} {r[3]:5.2f} | {r[4]:5.2f} | {r[5]:5.2f} | {r[6]:5.2f} {r[7]:5.2f} {r[8]:.4f}")
