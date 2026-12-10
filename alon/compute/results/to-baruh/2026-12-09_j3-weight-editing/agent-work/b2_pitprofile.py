"""Profiles of conv features against the distance D to a pit (baseline trace). Statistics only.
Rank: features whose mean in a D range is high at both pits and low where no pit is on screen.
usage: b2_pitprofile.py DLO DHI [ntop]"""
import sys

import numpy as np

np.set_printoptions(linewidth=250, precision=2, suppress=True)
dlo, dhi = int(sys.argv[1]), int(sys.argv[2])
ntop = int(sys.argv[3]) if len(sys.argv) > 3 else 25
t = np.load("log/calls/000/trace.npz")
z = np.load("work/feat_000.npz")
F, valid = z["feat"].astype(np.float32), z["valid"]
x = t["x_before"]


def rng(p, lo, hi):
    return valid & (p - x >= lo) & (p - x <= hi)


near_any = rng(1104, -60, 150) | rng(1376, -60, 150)
out = valid & ~near_any
m1, m2 = F[rng(1104, dlo, dhi)].mean(0), F[rng(1376, dlo, dhi)].mean(0)
omean, o99 = F[out].mean(0), np.percentile(F[out], 99, axis=0)
score = np.minimum(m1, m2) - 4 * omean - 0.5 * o99
order = np.argsort(-score)[:ntop]
edges = np.arange(133, -45, -14)  # D bins: 133..119, 119..105, ...
print("D bins (upper edge):", edges[:-1].tolist())
print("feature (ch,r,c)  else: mean 99%   | profile pit 1 / pit 2 (mean activation per D bin)")
for f in order:
    c, r, cc = f // 49, (f % 49) // 7, f % 7
    for p in (1104, 1376):
        prof = [F[rng(p, edges[i + 1] + 1, edges[i]), f].mean() for i in range(len(edges) - 1)]
        head = f"{f:5d} ({c:2d},{r},{cc}) {omean[f]:5.3f} {o99[f]:5.2f} |" if p == 1104 else " " * 31 + "|"
        print(head + " ".join(f"{v:5.2f}" for v in prof))
