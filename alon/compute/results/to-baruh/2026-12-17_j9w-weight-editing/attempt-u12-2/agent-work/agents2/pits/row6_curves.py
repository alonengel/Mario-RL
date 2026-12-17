"""Real-data curves of ground-row conv features (rows 5-6, cols 3-6) vs. the next pit edge's screen column p.
Only states where Mario runs right (dx >= 8 to next decision) so the scene/camera relation is the usual one."""
from pathlib import Path

import numpy as np

from common import feats, trace

HERE = Path(__file__).resolve().parent
D = np.load(HERE / "data.npz")
Fs = {c: feats(c)[0] for c in (0, 1, 2)}
Ts = {c: trace(c) for c in (0, 1, 2)}
F = np.stack([Fs[c][i] for c, i in zip(D["call"], D["tidx"])])
dx = np.array([Ts[c]["x_before"][i + 1] - Ts[c]["x_before"][i] if i + 1 < len(Ts[c]["x_before"]) else 0
               for c, i in zip(D["call"], D["tidx"])])
x = D["x"]
pit = np.where(x < 1140, 1, 2)
p = np.where(pit == 1, D["p1"], D["p2"])
mc = D["mcol"]
print("Mario screen col in states with pit edge 0-24 px ahead: ",
      np.percentile(mc[(np.where(pit == 1, 1104 - x, 1376 - x) > 0) & (np.where(pit == 1, 1104 - x, 1376 - x) <= 24)], [5, 25, 50, 75, 95]))
run = dx >= 8
edges = np.arange(10, 86, 2)
for ch in (2, 4, 6, 8, 15, 24, 25, 26, 38, 40, 46, 48, 51, 53, 54, 56, 63):
    for r in (5, 6):
        for c in (3, 4, 5, 6):
            f = ch * 49 + r * 7 + c
            v = F[:, f]
            if v.max() < 0.3:
                continue
            out = []
            for pt in (1, 2):
                cur = []
                for b in edges:
                    m = run & (pit == pt) & (p >= b) & (p < b + 2)
                    cur.append(v[m].mean() if m.sum() >= 2 else np.nan)
                out.append(cur)
            s1 = "".join(" ." if np.isnan(a) else f"{min(9, int(round(a))):2d}" for a in out[0])
            s2 = "".join(" ." if np.isnan(a) else f"{min(9, int(round(a))):2d}" for a in out[1])
            rng = np.nanmax(out[0] + out[1]) - np.nanmin(out[0] + out[1])
            if rng >= 1.0:
                print(f"f{f:4d} c{ch:2d} r{r} c{c} | pit1 {s1} | pit2 {s2}")
print("p bins:", " ".join(str(b) for b in edges[::5]), "(every 5th bin; each char pair = 2 columns)")
