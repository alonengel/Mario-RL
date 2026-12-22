"""Features for 'Mario is moving up, 3-6 rows above the ground' (rows 4..7), columns 7 and 8.  Pool of calls 0-4.
Listed with the false-alarm rates that matter for a 'hold A' unit: falling, standing (ground / elevated), frozen standing maps."""
import sys, os
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=2, suppress=True)
if not os.path.exists("work/pool5.npz") or len(sys.argv) > 1:
    w = load_w(); C3, ROWS, MC, GR, SS, HH = [], [], [], [], [], []
    for call in (0, 1, 2, 3, 4):
        t, r = load_trace(call); d = describe_all(t)
        s, valid = stacks(t)
        keep = np.flatnonzero(valid & (t["step"] < 450) & (d["mr"] >= 0))
        sk = s[keep]
        c3, _ = feats(w, sk)
        def mrow(p):
            ms = np.argwhere(p == 3); return ms[:, 0].max() if len(ms) else -1
        rows = np.array([[mrow(sk[i, f]) for f in range(4)] for i in range(len(sk))])
        C3.append(c3.astype(np.float16)); ROWS.append(rows); MC.append(d["mc"][keep]); GR.append(d["ground"][keep]); SS.append(sk)
    np.savez_compressed("work/pool5.npz", c3=np.concatenate(C3), rows=np.concatenate(ROWS), mc=np.concatenate(MC), gr=np.concatenate(GR), S=np.concatenate(SS))
z = np.load("work/pool5.npz"); c3, rows, mc, gr, S = z["c3"].astype(np.float32), z["rows"], z["mc"], z["gr"], z["S"]
fz = np.load("work/freeze.npz"); f3 = fz["c3"].astype(np.float32)
r0, r1, r2, r3 = rows.T
ok = (rows >= 0).all(1)
tau = 0.3
A = c3 > tau; FA = (f3 > tau).mean(0)
c78 = ok & ((mc == 7) | (mc == 8))
neg = np.maximum.reduce([A[c78 & (r2 < r3)].mean(0), A[c78 & gr & (r2 == r3) & (r1 == r3) & (r3 == 10)].mean(0), A[c78 & gr & (r2 == r3) & (r1 == r3) & (r3 < 10)].mean(0), FA,
                         A[c78 & ~gr & (r2 == r3)].mean(0)])
for col in (7, 8):
    cc = ok & (mc == col)
    for row in (7, 6, 5, 4):
        tm = cc & (r2 > r3) & (r3 == row)
        if tm.sum() < 20: continue
        pos = A[tm].mean(0)
        score = pos - 2.5 * neg
        idx = np.argsort(-score.ravel())[:6]
        print(f"\ncol {col}, rising into row {row} (n={int(tm.sum())}): feature | P(active) | falling | stand ground | stand elevated | same-row in air | frozen standing | rising other rows 7,6,5,4 same col | rising col {15 - col}")
        for i in idx:
            k, R, C = np.unravel_index(i, score.shape)
            v = A[:, k, R, C]
            oth = " ".join(f"{v[cc & (r2 > r3) & (r3 == rr)].mean():.2f}" for rr in (9, 8, 7, 6, 5, 4))
            oc = ok & (mc == 15 - col)
            print(f"   {k:2d}@({R},{C}) | {pos[k, R, C]:.2f} | {v[c78 & (r2 < r3)].mean():.3f} | {v[c78 & gr & (r2 == r3) & (r1 == r3) & (r3 == 10)].mean():.3f} | {v[c78 & gr & (r2 == r3) & (r1 == r3) & (r3 < 10)].mean():.3f} | "
                  f"{v[c78 & ~gr & (r2 == r3)].mean():.3f} | {FA[k, R, C]:.3f} | rows 9..4: {oth} | {v[oc & (r2 > r3) & (r3 == row)].mean():.2f}")
