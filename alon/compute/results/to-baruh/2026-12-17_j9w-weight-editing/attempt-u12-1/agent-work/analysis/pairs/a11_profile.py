"""x-profile of one unit's pre-activation over all valid rows of calls 0-3 (step-2 network), split ground / air,
plus the top rows outside the post-pit-2 zone (x 1424-1545).
Usage: python work/analysis/pairs/a11_profile.py UNIT [T]"""
import sys
import numpy as np
from pairrows import pair_rows
from pairlib import short

u = int(sys.argv[1])
T = float(sys.argv[2]) if len(sys.argv) > 2 else None
P = [pair_rows(c, with_goombas=False) for c in range(4)]
cat = lambda k: np.concatenate([p[k] for p in P])  # noqa: E731
pre, x, gnd = cat("pre")[:, u], cat("x"), cat("gnd")
call = np.concatenate([np.full(len(p["x"]), c) for c, p in enumerate(P)])
ep, st, act = cat("ep"), cat("step"), cat("action")
edges = list(range(0, 1300, 50)) + list(range(1300, 2000, 25)) + [4000]
print(f"unit {u}: x bin | ground n, median, p90, max | air n, median, p90, max")
for a, b in zip(edges[:-1], edges[1:]):
    m = (x >= a) & (x < b)
    if not m.any():
        continue
    g, ai = pre[m & gnd], pre[m & ~gnd]
    fmt = lambda v: f"{len(v):5d} {np.median(v):7.2f} {np.percentile(v, 90):7.2f} {v.max():7.2f}" if len(v) else "    0"  # noqa
    print(f"  {a:4d}-{b:4d} | {fmt(g)} | {fmt(ai)}")
out = (x < 1424) | (x > 1545)
o = np.flatnonzero(out)
top = o[np.argsort(-pre[o])[:25]]
print("top rows outside x 1424-1545:")
for k in top:
    print(f"  call {call[k]} ep {ep[k]:2d} s{st[k]:4d} x {x[k]:5d} {'G' if gnd[k] else 'air'} act {short(act[k]):3s} pre {pre[k]:7.2f}")
if T is not None:
    print(f"rows with pre > {T}: outside {int((pre[out] > T).sum())}, inside {int((pre[~out] > T).sum())}")
