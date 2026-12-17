"""Tuning of conv features to the pit's screen position, measured on recorded frames.

For states in the pit regions with a measured camera, p = screen column of the pit's left edge. Bins of 3 columns.
Background 'open' = states with no pit within the view-relevant range and no pipe: x 40-230 (level start) and
x 1150-1290 / 1440-1560 where the pit edge is behind Mario (p < 20) or far (p > 84).
Prints, for features with a peak in the J range p 40-48, the curve and the open-background stats.
"""
from pathlib import Path

import numpy as np

from common import feats, trace

HERE = Path(__file__).resolve().parent
D = np.load(HERE / "data.npz")
Fs = {c: feats(c)[0] for c in (0, 1, 2)}
Xs = {c: trace(c)["x_before"] for c in (0, 1, 2)}
F = np.stack([Fs[c][i] for c, i in zip(D["call"], D["tidx"])])
p1, p2, x = D["p1"], D["p2"], D["x"]
# which pit is the 'next' one: pit 1 if x < 1136, else pit 2
p = np.where(x < 1140, p1, p2)
use = (D["camsrc"] == 1) | ((p > -5) & (p < 90))
bins = np.arange(-6, 90, 3)
# background: open states from all calls
bgF = []
for c in (0, 1, 2):
    xx = Xs[c]
    m = ((xx >= 40) & (xx <= 230))
    bgF.append(Fs[c][m])
bgF = np.concatenate(bgF)
# states after the pits where the next pit is far: x 1150-1250 (pit 2 at p > 84 for these)
m_mid = (x >= 1150) & (x <= 1240)
print("open background states", len(bgF), " between-pit states", m_mid.sum())
Jm = use & (p >= 40) & (p <= 48)
Rm = use & (p > 48) & (p <= 56)
print("J states", Jm.sum(), "R states", Rm.sum())
active = np.flatnonzero(F.max(0) > 0.5)
rows = []
for f in active:
    v = F[:, f]
    j = v[Jm].mean()
    other = v[use & ((p < 34) | (p > 62))]
    sep = (j - other.mean()) / (other.std() + 0.2)
    rows.append((sep, f, j, v[Rm].mean(), other.mean(), np.percentile(other, 95), bgF[:, f].mean(),
                 np.percentile(bgF[:, f], 95), v[m_mid].mean()))
rows.sort(reverse=True)
print("sep  feat(ch r c)    J   R  other other_p95 | open_mean open_p95 | between-pits mean")
for r in rows[:30]:
    f = r[1]
    print(f"{r[0]:5.2f} f{f:4d}(c{f // 49:2d} r{(f % 49) // 7} c{f % 7}) {r[2]:5.2f} {r[3]:5.2f} {r[4]:5.2f} {r[5]:5.2f} | {r[6]:5.2f} {r[7]:5.2f} | {r[8]:5.2f}")
# curves for the top 8
print("\ncurves (mean activation per 3-col bin of p; bins start at", bins[0], ")")
for r in rows[:12]:
    f = r[1]
    cur = []
    for b in bins:
        m = use & (p >= b) & (p < b + 3)
        cur.append(F[m, f].mean() if m.sum() >= 3 else np.nan)
    print(f"f{f:4d}: " + " ".join("  . " if np.isnan(c) else f"{c:4.1f}" for c in cur))
