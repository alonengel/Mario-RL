"""PV activation as a function of where the pit is (first pit column on the map) and Mario's column, on the ground, scrolling."""
import numpy as np
from common import *
from desc import describe
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/pool6.npz"); c3low, S, X, Q = z["c3low"].astype(np.float32), z["S"], z["x"], z["q"]
P = S[:, 3]
pre = sum(c3low[:, k, 2, 7] for k in (52, 58, 23, 0, 34))
a = np.maximum(pre - 0.5, 0)
pitcol = (P[:, 11, :] == 0) & (P[:, 12, :] == 0)
first = np.where(pitcol.any(1), pitcol.argmax(1), -1)
width = pitcol.sum(1)
dd = [describe(p) for p in P]
mr = np.array([x["mr"] for x in dd]); mc = np.array([x["mc"] for x in dd]); gr = np.array([x["ground"] for x in dd])
J = [2, 4, 5, 7, 9]; NJ = [0, 1, 3, 6, 8, 10, 11]
jc = Q[:, J].max(1) - Q[:, NJ].max(1)
for zn, zm in (("pit 1 (2 wide), x 900-1140", (X >= 900) & (X <= 1140)), ("pit 2 (3 wide), x 1180-1420", (X >= 1180) & (X <= 1420)), ("staircase-2 pit, x 2280-2460", (X >= 2280) & (X <= 2460))):
    print(f"\n{zn}: first pit column on the map -> n, P(PV active), mean act | on-ground states: P(A greedy), median jump wish")
    for c in range(15, 7, -1):
        m = zm & (first == c)
        if m.sum() < 5: continue
        mg = m & gr
        print(f"   first pit col {c:2d}: n={int(m.sum()):4d} active {np.mean(a[m] > 0):.2f} mean act {a[m].mean():.2f} | Mario col mode {np.bincount(mc[m]).argmax()} | ground n={int(mg.sum())} P(A) {np.mean(jc[mg] > 0) if mg.sum() else float('nan'):.2f} median wish {np.median(jc[mg]) if mg.sum() else float('nan'):.1f}")
