"""Fine tuning (1-column bins) of ground-row conv features to the pit edge's screen column, per pit,
plus their distribution in all other recorded states (any x, any call) as false-positive reference."""
from pathlib import Path

import numpy as np

from common import feats, trace

HERE = Path(__file__).resolve().parent
D = np.load(HERE / "data.npz")
Fs = {c: feats(c)[0] for c in (0, 1, 2)}
F = np.stack([Fs[c][i] for c, i in zip(D["call"], D["tidx"])])
x = D["x"]
pit = np.where(x < 1140, 1, 2)
p = np.where(pit == 1, D["p1"], D["p2"])
# all states (all calls) for the reference distribution, excluding those with a pit edge at p in [28, 62]
allF = np.concatenate([Fs[c] for c in (0, 1, 2)])
key = set(zip(D["call"].tolist(), D["tidx"].tolist()))
inzone = np.zeros(len(allF), bool)
off = 0
for c in (0, 1, 2):
    n = len(Fs[c])
    for k, (cc, ti) in enumerate(zip(D["call"], D["tidx"])):
        if cc == c and 28 <= p[k] <= 62:
            inzone[off + ti] = True
    off += n
ref = allF[~inzone]
print("reference states", len(ref))
cands = [f for f in range(3136) if (f % 49) // 7 >= 4 and F[:, f].max() > 0.5]
rows = []
for f in cands:
    v = F[:, f]
    cur1 = np.array([v[(pit == 1) & (p >= b) & (p < b + 1)].mean() if ((pit == 1) & (p >= b) & (p < b + 1)).sum() >= 2 else np.nan for b in range(30, 62)])
    cur2 = np.array([v[(pit == 2) & (p >= b) & (p < b + 1)].mean() if ((pit == 2) & (p >= b) & (p < b + 1)).sum() >= 2 else np.nan for b in range(30, 62)])
    j1 = np.nanmean(cur1[10:15])  # p 40..44
    j2 = np.nanmean(cur2[10:15])
    far1 = np.nanmax(cur1[19:])   # p >= 49
    far2 = np.nanmax(cur2[19:])
    r99 = np.percentile(ref[:, f], 99)
    rows.append((min(j1, j2) - max(far1, far2, r99), f, j1, j2, far1, far2, r99, cur1, cur2))
rows.sort(key=lambda r: -r[0])
for r in rows[:14]:
    f = r[1]
    print(f"f{f:4d}(c{f // 49:2d} r{(f % 49) // 7} c{f % 7}) score {r[0]:5.2f}  J1 {r[2]:.2f} J2 {r[3]:.2f} far1 {r[4]:.2f} far2 {r[5]:.2f} ref99 {r[6]:.2f}")
    print("    pit1 p30..61: " + " ".join("  . " if np.isnan(c) else f"{c:4.1f}" for c in r[7]))
    print("    pit2 p30..61: " + " ".join("  . " if np.isnan(c) else f"{c:4.1f}" for c in r[8]))
