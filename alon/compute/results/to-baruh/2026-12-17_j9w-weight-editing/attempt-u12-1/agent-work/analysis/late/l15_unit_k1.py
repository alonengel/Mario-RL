"""Distribution of a unit's activation (try1) at k = 0..3 after every take-off, by take-off region (both calls).
Usage: python work/analysis/late/l15_unit_k1.py U"""
import sys
import numpy as np
from latelib import load, HERE

u = int(sys.argv[1])
REG = [("start", 0, 200), ("G1", 200, 330), ("bricks", 330, 420), ("pipe1", 420, 480), ("pipe2", 480, 615),
       ("pipe3", 615, 740), ("pipe4", 740, 915), ("pit1", 915, 1110), ("MID", 1140, 1200), ("post", 1200, 1330),
       ("pit2", 1330, 1430), ("far", 1430, 4000)]
vals = {(n, k): [] for n, _, _ in REG for k in range(4)}
for call in (0, 1):
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    pos = {r: j for j, r in enumerate(c["rows"])}
    ep, st, xb = tr["episode"], tr["step"], tr["x_before"]
    for i0 in np.flatnonzero(z["jump_start"]):
        reg = next((n for n, a, b in REG if a <= xb[i0] < b), None)
        if reg is None:
            continue
        for k in range(4):
            i = i0 + k
            if i < len(ep) and ep[i] == ep[i0] and st[i] == st[i0] + k and i in pos:
                vals[(reg, k)].append(c["h"][pos[i], u])
print(f"unit {u}: per region and k: n, p10 / p50 / p90 / max")
for n, _, _ in REG:
    line = []
    for k in range(4):
        v = np.array(vals[(n, k)])
        line.append(f"k{k} n{len(v):3d} {np.percentile(v,10):5.1f}/{np.percentile(v,50):5.1f}/{np.percentile(v,90):5.1f}/{v.max():5.1f}"
                    if len(v) else f"k{k} -")
    print(f" {n:7s} " + " | ".join(line))
