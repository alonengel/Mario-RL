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
w = dict(np.load(wpath))
F = np.load(f"work/F_{call}.npy"); ok = np.load(f"work/ok_{call}.npy")
Q, H = head(w, F)
ep, x, a = t["episode"], t["x_before"], t["action"]
rows = []
for i in np.flatnonzero(ok & (((x >= 718) & (x <= 723)) | ((x >= 893) & (x <= 899))) & (t["q"].max(1) < 30)):
    p = t["picture"][i]; pl = pipe_left(p)
    if pl is None or pl < 10: continue
    mr = mario_low(p, pl - 7, pl - 2)
    if mr is not None: rows.append((mr, i))
rows = np.array(rows)
for lo, hi in [(68, 72), (64, 68), (60, 64), (56, 60), (40, 56)]:
    sel = rows[(rows[:, 0] >= lo) & (rows[:, 0] < hi), 1]
    if len(sel) == 0: continue
    pc = lambda d: np.percentile(d, [10, 50, 90]).round(2)
    print(f"rows {lo}-{hi} n={len(sel):4d} RA-RB {pc(Q[sel,2]-Q[sel,3])} RA-R {pc(Q[sel,2]-Q[sel,1])} RAB-RB {pc(Q[sel,4]-Q[sel,3])} | argmax:",
          " ".join(f"{n}={k}" for n, k in zip(NAMES, np.bincount(Q[sel].argmax(1), minlength=12)) if k))
