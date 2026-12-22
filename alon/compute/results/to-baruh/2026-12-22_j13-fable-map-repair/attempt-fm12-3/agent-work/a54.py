"""Compact screening table (pool of calls 0-3) for candidate falling features, by Mario column 7, 8, 9, 10."""
import sys
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/pool4.npz"); c3, rows, mc, gr, S = z["c3"].astype(np.float32), z["rows"], z["mc"], z["gr"], z["S"]
r0, r1, r2, r3 = rows.T
ok = (rows >= 0).all(1)
static = ok & (S[:, 0] == S[:, 3]).all(axis=(1, 2)) & (S[:, 1] == S[:, 3]).all(axis=(1, 2)) & (S[:, 2] == S[:, 3]).all(axis=(1, 2))
mstill = ok & (r0 == r3) & (r1 == r3) & (r2 == r3) & gr
tau = 0.3
chans = [int(a) for a in sys.argv[1].split(",")] if len(sys.argv) > 1 else [11]
cells = [(R, C) for R in (2, 3, 4, 5, 6) for C in (3, 4, 5)]
print(f"static stacks {int(static.sum())}; standing(4f) by col 7,8,9,10: {[int((mstill & (mc == c)).sum()) for c in (7, 8, 9, 10)]}")
print("feature | static | stand c7 c8 c9 c10 | rise c7 c8 c9 c10 | fall col7 rows 5..10 | fall col8 rows 5..10 | fall col9 rows 5..10 | fall col10 rows 5..10")
for k in chans:
    for R, C in cells:
        v = c3[:, k, R, C] > tau
        def fr(col):
            return " ".join((f"{v[ok & (mc == col) & (r2 < r3) & (r3 == r)].mean():.2f}" if (ok & (mc == col) & (r2 < r3) & (r3 == r)).sum() >= 8 else " -- ") for r in range(5, 11))
        st = " ".join(f"{v[mstill & (mc == c)].mean():.2f}" for c in (7, 8, 9, 10))
        ri = " ".join(f"{v[ok & (mc == c) & (r2 > r3)].mean():.2f}" for c in (7, 8, 9, 10))
        if max(v[ok & (mc == c) & (r2 < r3)].mean() for c in (7, 8, 9, 10)) < 0.12:
            continue
        print(f" {k:2d}@({R},{C}) | {v[static].mean():.3f} | {st} | {ri} | {fr(7)} | {fr(8)} | {fr(9)} | {fr(10)}")
