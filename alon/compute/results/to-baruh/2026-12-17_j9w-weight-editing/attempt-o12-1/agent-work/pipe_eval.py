"""Argmax by Mario height at pipes (states from a trace) for given weights; plus number of changed high-Q decisions vs base."""
import numpy as np, sys
sys.path.insert(0, "work")
from common import *
from mario_row import pipe_left
def mario_low(p, c0, c1):
    p = p.astype(int)
    band = p[14:71, c0:c1]
    rows = np.flatnonzero((np.abs(band - 137) > 8).any(1))
    return None if len(rows) == 0 else int(rows.max() + 14)
call, wpath = sys.argv[1], sys.argv[2]
t, r = load_trace(call)
w = dict(np.load(wpath)); w0 = dict(np.load("base.npz"))
F = np.load(f"work/F_{call}.npy"); ok = np.load(f"work/ok_{call}.npy")
Q, H = head(w, F); Q0, _ = head(w0, F)
x = t["x_before"]
rows = []
for i in np.flatnonzero(ok & (((x >= 718) & (x <= 723)) | ((x >= 893) & (x <= 899))) & (t["q"].max(1) < 30)):
    p = t["picture"][i]; pl = pipe_left(p)
    if pl is None or pl < 10: continue
    mr = mario_low(p, pl - 7, pl - 2)
    if mr is not None: rows.append((mr, i))
rows = np.array(rows)
for lo, hi in [(68, 72), (64, 68), (56, 64), (40, 56)]:
    sel = rows[(rows[:, 0] >= lo) & (rows[:, 0] < hi), 1]
    print(f"  rows {lo}-{hi} n={len(sel):4d} argmax:", " ".join(f"{n}={k}" for n, k in zip(NAMES, np.bincount(Q[sel].argmax(1), minlength=12)) if k))
hi_ = ok & (Q0.max(1) >= 15)
print(f"  high-Q (>=15) decisions changed vs base: {(Q[hi_].argmax(1) != Q0[hi_].argmax(1)).sum()} of {hi_.sum()}")
