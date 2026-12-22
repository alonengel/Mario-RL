"""Pit-veto unit PV = ReLU(ch52 + ch58 + ch23 + ch0 + ch34 at cell (6,7) - theta): where is it active, how strongly,
and how large is the network's wish to press A in those states (recorded Q of calls 3-6)?"""
import numpy as np
from common import *
from desc import describe
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/pool6.npz"); c3low, S, X, Q, CALL = z["c3low"].astype(np.float32), z["S"], z["x"], z["q"], z["call"]
P = S[:, 3]
J = [2, 4, 5, 7, 9]; NJ = [0, 1, 3, 6, 8, 10, 11]
pre = sum(c3low[:, k, 2, 7] for k in (52, 58, 23, 0, 34))
dd = [describe(p) for p in P]
mr = np.array([x["mr"] for x in dd]); mc = np.array([x["mc"] for x in dd]); gr = np.array([x["ground"] for x in dd])
e_dx = np.array([x["e_dx"] for x in dd]); wall_dx = np.array([x["wall_dx"] for x in dd]); pit_dx = np.array([x["pit_dx"] for x in dd])
jc = Q[:, J].max(1) - Q[:, NJ].max(1)
pitcol = (P[:, 11, :] == 0) & (P[:, 12, :] == 0)
in1215 = pitcol[:, 12:16].any(1)
moving = ~((S[:, 0] == S[:, 3]).all(axis=(1, 2)) & (S[:, 2] == S[:, 3]).all(axis=(1, 2)))
for th in (0.5,):
    a = np.maximum(pre - th, 0)
    print(f"theta {th}: PV active in {np.mean(a > 0):.3f} of all states; given pit in cols 12-15: {np.mean(a[in1215] > 0):.2f}; given no pit there: {np.mean(a[~in1215] > 0):.4f}")
    print("   activation when active: pct 10/50/90:", np.percentile(a[a > 0], [10, 50, 90]))
    zones = {"pit 1 approach (x 960-1090)": (X >= 960) & (X <= 1090), "pit 2 approach (x 1230-1360)": (X >= 1230) & (X <= 1360), "staircase 2 approach (x 2300-2420)": (X >= 2300) & (X <= 2420)}
    for zn, zm in zones.items():
        m = zm & gr & (mr == 10)
        print(f"   {zn}: on ground n={int(m.sum())}: PV active {np.mean(a[m] > 0):.2f}, mean act {a[m].mean():.2f}; P(A greedy) {np.mean(jc[m] > 0):.2f}; jc pct 25/50/75/90 {np.percentile(jc[m], [25, 50, 75, 90])}")
        ma = zm & ~gr
        print(f"   {'':30s} in the air n={int(ma.sum())}: PV active {np.mean(a[ma] > 0):.2f}, mean act {a[ma].mean():.2f}")
    # the early take-off states before staircase 2
    m = (X >= 2326) & (X <= 2350) & gr & (mr == 10)
    print(f"   early take-off zone x 2326-2350 on ground: n={int(m.sum())} PV active {np.mean(a[m] > 0):.2f} act pct 10/50/90 {np.percentile(a[m], [10, 50, 90])} | jc pct 10/50/90 {np.percentile(jc[m], [10, 50, 90])}")
    m = (X >= 2351) & (X <= 2372) & gr
    print(f"   at the first step x 2351-2372 on ground: n={int(m.sum())} PV active {np.mean(a[m] > 0):.2f} | moving {np.mean(moving[m]):.2f} | jc pct 10/50/90 {np.percentile(jc[m], [10, 50, 90])}")
    # with an enemy close while the veto is on
    m = (a > 0) & gr & (e_dx <= 3)
    print(f"   PV active & enemy within 3 on the ground: n={int(m.sum())} (x zones: {np.histogram(X[m], bins=[0, 900, 1200, 1500, 2300, 2500, 3300])[0]}); jc pct 25/50/75 {np.percentile(jc[m], [25, 50, 75]) if m.sum() else None}")
    m = (a > 0) & gr & (pit_dx <= 2) & (mr == 10)
    print(f"   PV active & a pit within 2 on the ground (second pit column etc.): n={int(m.sum())}, mean act {a[m].mean() if m.sum() else 0:.2f}")
