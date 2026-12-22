"""On the top of the second staircase (Mario row 6 standing, x 2416..2446): the decision to jump.
Q margins by x, and which hidden units are active there (candidates to give a vote).  Calls 5-8."""
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
w = load_w(); W8 = w["8.weight"]
J = [2, 4, 5, 7, 9]; NJ = [0, 1, 3, 6, 8, 10, 11]
cj = W8[J].mean(0) - W8[NJ].mean(0)
rows = []
for call in (5, 6, 7, 8):
    t, r = load_trace(call)
    H = t["hidden"]; Q = t["q"]; x = t["x_before"]
    for i in np.flatnonzero((x >= 2416) & (x <= 2446)):
        p = t["picture"][i]; ms = np.argwhere(p == 3)
        if len(ms) != 1: continue
        mr, mc = ms[0]
        if mr != 6: continue
        # standing on the top (pixel-wise he can still stand a few px past the map cell)
        prev_same = i > 0 and t["episode"][i - 1] == t["episode"][i] and (np.argwhere(t["picture"][i - 1] == 3)[:, 0] == 6).all() if i > 0 and (t["picture"][i - 1] == 3).any() else False
        if not prev_same: continue
        pitc = np.flatnonzero((p[11] == 0) & (p[12] == 0))
        dx = int(pitc.min() - mc) if len(pitc) else 99
        jc = Q[i][J].max() - Q[i][NJ].max()
        rows.append((call, int(t["episode"][i]), int(x[i]), int(mc), dx, float(jc), int(Q[i].argmax()), bool(t["random"][i]), H[i].copy()))
print("decisions on the top (second consecutive frame in row 6):", len(rows))
xs = np.array([r_[2] for r_ in rows]); jcs = np.array([r_[5] for r_ in rows]); dxs = np.array([r_[4] for r_ in rows]); Hs = np.stack([r_[8] for r_ in rows])
for lo, hi in ((2416, 2423), (2424, 2431), (2432, 2437), (2438, 2441), (2442, 2446)):
    m = (xs >= lo) & (xs <= hi)
    if m.sum():
        print(f"  x {lo}-{hi}: n={int(m.sum()):3d} pit dx values {sorted(set(dxs[m]))} | jump wish pct 10/50/90: {np.percentile(jcs[m], [10, 50, 90])} | P(A greedy) {np.mean(jcs[m] > 0):.2f}")
edge = (xs >= 2430) & (xs <= 2441)
print("\nunits most active in the edge decisions (x 2430-2441): mean activation, min, their mean elsewhere on this top (x<2430), jump contrast")
mu = Hs[edge].mean(0); mn = Hs[edge].min(0); other = Hs[(xs < 2430)].mean(0)
for u in np.argsort(-mn)[:14]:
    print(f"   unit {u:3d}: mean {mu[u]:5.1f} min {mn[u]:5.1f} | x<2430 mean {other[u]:5.1f} | cj {cj[u]:+.2f}")
print("pit units at the edge decisions: 462 mean %.1f min %.1f | 263 mean %.1f min %.1f | 482 mean %.1f min %.1f | 107 mean %.1f" % (mu[462], mn[462], mu[263], mn[263], mu[482], mn[482], mu[107]))
np.savez("work/stairtop.npz", xs=xs, jcs=jcs, Hs=Hs, dxs=dxs)
