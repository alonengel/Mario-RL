"""Push size for a left veto carried by a thresholded copy h = relu(pre_u - T) (or by the existing step-2 unit given as
'unit2'): for every row with h > 0 (calls 0-3) list zone counts, and for step-2 greedy-left non-random rows the needed
push delta = lead / h (the copy lowers all four left actions by delta * h). Prints the rows.
Usage: python work/analysis/lateleft/ll13_sizes.py U T     (U = source unit; use U=2 T=0 for the step-2 EDGE unit)"""
import sys
import numpy as np
from lllib import load, LEFT, NONLEFT, NAMES, left_lead, zone_of, ZNAMES

u, T = int(sys.argv[1]), float(sys.argv[2])
need, cnt = [], {}
print(f"source unit {u}, threshold {T}")
print(f"{'c':>1s} {'ep':>2s} {'step':>4s} {'x':>5s} {'feet':>4s} {'zone':>7s} {'h':>5s} {'s2-g':>5s} {'lead':>5s} {'need':>6s} {'repl':>5s}")
for call in (0, 1, 2, 3):
    d = load(call)
    tr, z, rows, pre, q2 = d["tr"], d["z"], d["rows"], d["pre"], d["q2"]
    h = np.maximum(pre[:, u] - T, 0)
    x = tr["x_before"][rows]
    zz = zone_of(x)
    for zi in np.unique(zz[h > 0]):
        cnt[ZNAMES[zi]] = cnt.get(ZNAMES[zi], 0) + int(((h > 0) & (zz == zi)).sum())
    g = q2.argmax(1)
    sel = np.flatnonzero((h > 0) & np.isin(g, LEFT) & ~tr["random"][rows])
    for p in sel:
        i = rows[p]
        ld = left_lead(q2[p])
        repl = NONLEFT[int(np.argmax(q2[p][NONLEFT]))]
        need.append((ld / h[p], x[p], h[p]))
        print(f"{call:1d} {int(tr['episode'][i]):2d} {int(tr['step'][i]):4d} {int(x[p]):5d} {int(z['mario_row_bottom'][i]):4d} "
              f"{ZNAMES[zz[p]]:>7s} {h[p]:5.2f} {NAMES[g[p]]:>5s} {ld:5.2f} {ld / h[p]:6.2f} {NAMES[repl]:>5s}")
print("rows with h > 0 by zone (calls 0-3):", cnt)
if need:
    nd = np.array([t[0] for t in need])
    print(f"greedy-left rows with h > 0: {len(nd)}; needed delta quantiles 25/50/75/90: "
          f"{np.quantile(nd, [0.25, 0.5, 0.75, 0.9]).round(2)}; covered by delta 1/2/3/5: "
          f"{[(nd <= dl).sum() for dl in (1, 2, 3, 5)]}")
