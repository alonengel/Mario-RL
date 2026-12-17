"""Hidden-unit (current network s2) pre-activation tuning vs distance to the next pit edge.
ahead = edge - x. Bins: <=-12 (past edge), (-12,0], (0,12], (12,24], (24,36], (36,60], (60,120], elsewhere (no pit within 120 ahead, all x).
"""
from pathlib import Path

import numpy as np

from common import feats, net, pre, trace

HERE = Path(__file__).resolve().parent
w = net("s2")
Z, X = [], []
for c in (0, 1, 2):
    f, ex, _ = feats(c)
    Z.append(pre(w, f))
    X.append(trace(c)["x_before"])
Z = np.concatenate(Z)
X = np.concatenate(X)
ahead = np.where(X < 1140, 1104 - X, 1376 - X)
pitreg = (X > 900) & (X < 1440)
bins = [("past", pitreg & (ahead <= -12)), ("-12..0", pitreg & (ahead > -12) & (ahead <= 0)),
        ("0..12", pitreg & (ahead > 0) & (ahead <= 12)), ("12..24", pitreg & (ahead > 12) & (ahead <= 24)),
        ("24..36", pitreg & (ahead > 24) & (ahead <= 36)), ("36..60", pitreg & (ahead > 36) & (ahead <= 60)),
        ("60..120", pitreg & (ahead > 60) & (ahead <= 120)), ("else", ~pitreg)]
J = bins[2][1]
oth = (~J)
score = []
for u in range(512):
    z = Z[:, u]
    if z[J].mean() <= 0:
        continue
    # separation: J p25 vs. max over other bins of their p90
    p25 = np.percentile(z[J], 25)
    worst = max(np.percentile(z[m], 90) for name, m in bins if name != "0..12" and m.sum() > 0)
    score.append((p25 - worst, u))
score.sort(reverse=True)
print("units with highest (J p25 - max other-bin p90):")
for s, u in score[:15]:
    z = Z[:, u]
    print(f"unit {u:3d} sep {s:6.2f} | " + " ".join(f"{name}:{np.median(z[m]):6.2f}" for name, m in bins))
