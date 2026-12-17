"""Where does a candidate edit change decisions? Histogram of changed decisions by x region and vertical state,
listing changed recorded jump starts and changed ascending decisions with A.
Usage: python work/analysis/enemies/replay_detail.py EDIT"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, base, valid_rows, obs_for, qh, NAMES  # noqa: E402
from replay import EDITS  # noqa: E402

name = sys.argv[1]
res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
rows = valid_rows(tr)
obs = obs_for(tr, rows)
w = {k: v.copy() for k, v in base().items()}
w = EDITS[name](w)
q1, _ = qh(w, obs)
q0 = tr["q"][rows]
g0, g1 = q0.argmax(1), q1.argmax(1)
HA = np.isin(np.arange(12), [2, 4, 5, 7, 9])
ch = g0 != g1
xb = tr["x_before"][rows]
ns = q0.max(1) >= 5
bins = [0, 100, 200, 236, 262, 320, 450, 540, 600, 640, 700, 740, 800, 900, 1100, 1300, 3200]
print(f"{name}: changed non-stuck decisions by x region (changed / non-stuck rows)")
for lo, hi in zip(bins[:-1], bins[1:]):
    m = ns & (xb >= lo) & (xb < hi)
    if m.sum():
        a = z["ascending"][rows] & m
        d = z["descending"][rows] & m
        g = z["on_ground"][rows] & m
        print(f"  x {lo:4d}-{hi:4d}: {ch[m].sum():3d}/{m.sum():4d} | asc {ch[a].sum():3d}/{a.sum():3d} desc {ch[d].sum():3d}/{d.sum():3d} ground {ch[g].sum():3d}/{g.sum():3d}")
js = z["jump_start"][rows] & ns & ch
print("changed recorded jump starts:", [(int(tr['episode'][rows[k]]), int(tr['step'][rows[k]]), int(xb[k]), NAMES[g0[k]] + '->' + NAMES[g1[k]]) for k in np.flatnonzero(js)])
