"""Are the silent states the ones where nothing moves on the map? (baseline trace)"""
import numpy as np

from conv import trace_stacks
from feat import labels
from lib import load

np.set_printoptions(linewidth=220, precision=2, suppress=True)
res, t = load(0)
st, valid = trace_stacks(t)
L = labels(t)
h, q = t["hidden"], t["q"]
non = (h > 0.05).sum(1)
same01 = (st[:, 0] == st[:, 1]).all(axis=(1, 2))
same12 = (st[:, 1] == st[:, 2]).all(axis=(1, 2))
same23 = (st[:, 2] == st[:, 3]).all(axis=(1, 2))
# Mario's cell the same in the 4 frames
mpos = [(st[:, k] == 3) for k in range(4)]
msame = np.array([(mpos[0][i] == mpos[3][i]).all() and (mpos[1][i] == mpos[3][i]).all() and (mpos[2][i] == mpos[3][i]).all() for i in range(len(st))])
m23 = np.array([(mpos[2][i] == mpos[3][i]).all() for i in range(len(st))])
allsame = same01 & same12 & same23
print("valid states:", valid.sum())
for name, m in (("all 4 maps identical", valid & allsame), ("Mario's cell identical in 4 maps (other things may move)", valid & msame & ~allsame),
                ("Mario same cell in the last 2 maps only", valid & m23 & ~msame), ("Mario's cell changed in the last decision", valid & ~m23)):
    print(f"{name:58s} n={m.sum():5d}  #on median {np.median(non[m]):4.0f} pct[5,25,75,95] {np.percentile(non[m], [5, 25, 75, 95])}  silent(<=4): {np.mean(non[m] <= 4):.3f}  qmax median {np.median(q[m].max(1)):.1f}")
# among 'Mario same cell in 4 maps', by column
m = valid & msame
for c in range(10):
    mm = m & (L["col"] == c)
    if mm.sum() > 5:
        print(f"   Mario still at col {c}: n={mm.sum():5d} silent {np.mean(non[mm] <= 4):.3f}  #on median {np.median(non[mm]):.0f}")
m = valid & ~m23
for c in range(10):
    mm = m & (L["col"] == c)
    if mm.sum() > 5:
        print(f"   Mario moved, col {c}: n={mm.sum():5d} silent {np.mean(non[mm] <= 4):.3f}  #on median {np.median(non[mm]):.0f}")
# by x progress per decision
dx = np.zeros(len(st))
dx[1:] = t["x_before"][1:] - t["x_before"][:-1]
dx[t["step"] == 0] = 0
for lo, hi in ((-99, -3), (-3, 0), (0, 1), (1, 4), (4, 8), (8, 99)):
    mm = valid & (dx >= lo) & (dx < hi)
    print(f"   x change in the last decision in [{lo},{hi}): n={mm.sum():5d} silent {np.mean(non[mm] <= 4):.3f} #on median {np.median(non[mm]):.0f}")
