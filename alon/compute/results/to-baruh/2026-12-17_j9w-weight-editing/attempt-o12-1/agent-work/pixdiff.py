import numpy as np, sys
sys.path.insert(0, "work")
from common import *
call = sys.argv[1]; e = int(sys.argv[2]); lo, hi = int(sys.argv[3]), int(sys.argv[4])
t, r = load_trace(call)
ep, st = t["episode"], t["step"]
idx = np.flatnonzero((ep == e) & (st >= lo) & (st <= hi))
P = t["picture"][idx].astype(int)
for k in range(1, len(idx)):
    d = np.abs(P[k] - P[k-1])
    ys, xs = np.nonzero(d > 8)
    if len(ys) == 0:
        print(st[idx[k]], "no change"); continue
    # cluster summary: bounding boxes of changed regions by rows
    print(st[idx[k]], f"changed px {len(ys)}", "rows", sorted(set((ys // 6 * 6).tolist())), "cols", sorted(set((xs // 6 * 6).tolist())))
