"""Which conv features signal 'pit edge close ahead'? Tuning of each feature vs. distance to the pit edge.

ahead = edge - x (px), edge = 1104 (pit 1) or 1376 (pit 2). Zone J = ahead in [0, 24] (the last two decisions on the
ground before the edge at full speed). Background = all other recorded states of all calls (any x).
Score: d' = (mean_J - mean_bg) / pooled sd, plus the fraction of background states above the J 10th percentile.
"""
from pathlib import Path

import numpy as np

from common import feats, trace

HERE = Path(__file__).resolve().parent
F, X, CALL = [], [], []
for c in (0, 1, 2):
    f, ex, _ = feats(c)
    t = trace(c)
    F.append(f)
    X.append(t["x_before"])
    CALL.append(np.full(len(f), c))
F = np.concatenate(F)
X = np.concatenate(X)
CALL = np.concatenate(CALL)
active = np.flatnonzero(F.max(0) > 0)
print("active features", len(active))
a1 = 1104 - X
a2 = 1376 - X
inJ1 = (a1 >= 0) & (a1 <= 24)
inJ2 = (a2 >= 0) & (a2 <= 24)
J = inJ1 | inJ2
near = ((a1 > -60) & (a1 < 200)) | ((a2 > -60) & (a2 < 200))
bg = ~near
print("J states", J.sum(), "(pit1", inJ1.sum(), "pit2", inJ2.sum(), ") background", bg.sum())
res = []
for f in active:
    v = F[:, f]
    mj1, mj2, mb = v[inJ1].mean(), v[inJ2].mean(), v[bg].mean()
    sd = np.sqrt(0.5 * (v[J].var() + v[bg].var())) + 1e-6
    p10 = min(np.percentile(v[inJ1], 10), np.percentile(v[inJ2], 10))
    fp = (v[bg] > p10).mean()
    res.append((f, mj1, mj2, mb, (min(mj1, mj2) - mb) / sd, p10, fp))
res.sort(key=lambda r: -r[4])
print("feature (ch,row,col): mean J1, mean J2, mean bg, d', J p10, bg frac > J p10")
for r in res[:25]:
    f = r[0]
    print(f"  f{f:4d} (c{f // 49:2d} r{(f % 49) // 7} c{f % 7}): {r[1]:6.2f} {r[2]:6.2f} {r[3]:6.2f}  d'={r[4]:5.2f}  p10={r[5]:5.2f} fp={r[6]:.3f}")
np.save(HERE / "tuning_rank.npy", np.array([r[0] for r in res]))
