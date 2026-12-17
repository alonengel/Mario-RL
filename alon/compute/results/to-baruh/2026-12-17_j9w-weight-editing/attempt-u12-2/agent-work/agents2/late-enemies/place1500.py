"""Candidate 'x~1500 approach' place features: print their values along every recorded trajectory through x 1400-1620,
and their distribution everywhere else (calls 0-2, exact rows)."""
import numpy as np

from common import SHORT, rows_of, trace

F = [114, 2517, 2752, 2778]
names = [f"ch{f // 49}r{(f % 49) // 7}c{f % 7}" for f in F]
print("features:", dict(zip(F, names)))
allv, allx = [], []
for call in (0, 1, 2):
    t = trace(call)
    v = t["feat"][:, F]
    allv.append(v[t["exact"]])
    allx.append(t["x_before"][t["exact"]])
    for e in range(30):
        rows = rows_of(t, e)
        x = t["x_before"][rows]
        k = np.flatnonzero((x >= 1440) & (x <= 1560))
        if len(k) == 0 or (call == 2 and e == 2):
            continue
        print(f"\nc{call} e{e} (max {t['res']['episodes'][e]['max_x']})")
        for j in k:
            i = rows[j]
            vv = t["feat"][i, F]
            print(f"   s{t['step'][i]} x{x[j]} {SHORT[t['action'][i]]:>3s}{'*' if t['random'][i] else ' '} "
                  + " ".join(f"{a:5.2f}" for a in vv) + f" | sum {vv.sum():5.2f}")
V = np.concatenate(allv)
X = np.concatenate(allx)
S = V.sum(1)
for (x0, x1) in [(0, 400), (400, 735), (735, 905), (905, 1400), (1400, 1480), (1480, 1530), (1530, 1600), (1600, 2000)]:
    m = (X >= x0) & (X < x1)
    if m.sum() == 0:
        continue
    print(f"x {x0}-{x1}: n={m.sum()} sum p50 {np.median(S[m]):.2f} p99 {np.percentile(S[m], 99):.2f} max {S[m].max():.2f}"
          + " | per-feature max " + " ".join(f"{V[m, j].max():.2f}" for j in range(len(F))))
