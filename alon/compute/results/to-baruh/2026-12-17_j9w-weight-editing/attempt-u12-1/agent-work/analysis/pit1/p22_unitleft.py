"""For a unit U and threshold T: coverage of the greedy-Left rows on/over pipe 4 (TARGET), the pipe-3 zone (P3),
before pipe 3 (EARLY) and after x 965 (LATE); per target game, which braking decisions would be covered.
Step-3 greedy, non-random rows, calls 0-4. Usage: python p22_unitleft.py U T
"""
import sys

import numpy as np

from p1lib import HERE, CALLS, cache, load, HOLDS_L, SHORT

u, T = int(sys.argv[1]), float(sys.argv[2])
zz = np.load(HERE / "zones.npz")
print(f"unit {u}, T {T}")
for call in CALLS:
    c = cache(call)
    res, tr, z = load(call)
    rows = c["rows"]
    g = c["q"].argmax(1)
    xb = tr["x_before"][rows]
    rb = z["mario_row_bottom"][rows]
    rnd = tr["random"][rows].astype(bool)
    left = HOLDS_L[g] & ~rnd
    pz = zz[f"zone_{call}"][rows]
    p = c["pre"][:, u]
    tgt = left & (xb >= 898) & (xb <= 965) & (rb >= 0) & (rb <= 66) & np.isin(pz, [0, 1])
    early = left & (xb < 736)
    p3 = left & (xb >= 736) & (xb < 898)
    late = left & (xb > 965)
    print(f"call {call}: TARGET {tgt.sum()} covered {(tgt & (p > T)).sum()} | P3 {p3.sum()} covered {(p3 & (p > T)).sum()} | "
          f"EARLY {early.sum()} covered {(early & (p > T)).sum()} (max {p[early].max():.2f}) | LATE {late.sum()} covered "
          f"{(late & (p > T)).sum()} (max {p[late].max():.2f})")
    for e in np.unique(tr["episode"][rows[tgt]]):
        m = np.flatnonzero(tgt & (tr["episode"][rows] == e))
        print(f"   e{e:2d}: " + " ".join(f"{xb[j]}:{p[j]:.1f}{'+' if p[j] > T else '-'}" for j in m))
