"""Pool calls 0-3 and screen conv3 features for 'Mario (given column) is coming down', with the checks used before:
silent while rising, silent in motionless pictures, silent while standing.  usage: a51.py COL [rebuild]"""
import sys, os
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=2, suppress=True)
col = int(sys.argv[1]) if len(sys.argv) > 1 else 8
if not os.path.exists("work/pool4.npz") or len(sys.argv) > 2:
    w = load_w(); C3, ROWS, MC, GR, SS = [], [], [], [], []
    for call in (0, 1, 2, 3):
        t, r = load_trace(call); d = describe_all(t)
        s, valid = stacks(t)
        keep = np.flatnonzero(valid & (t["step"] < 450) & (d["mr"] >= 0))
        sk = s[keep]
        c3, _ = feats(w, sk)
        def mrow(p):
            ms = np.argwhere(p == 3); return ms[:, 0].max() if len(ms) else -1
        rows = np.array([[mrow(sk[i, f]) for f in range(4)] for i in range(len(sk))])
        C3.append(c3.astype(np.float16)); ROWS.append(rows); MC.append(d["mc"][keep]); GR.append(d["ground"][keep]); SS.append(sk)
    np.savez_compressed("work/pool4.npz", c3=np.concatenate(C3), rows=np.concatenate(ROWS), mc=np.concatenate(MC), gr=np.concatenate(GR), S=np.concatenate(SS))
z = np.load("work/pool4.npz"); c3, rows, mc, gr, S = z["c3"].astype(np.float32), z["rows"], z["mc"], z["gr"], z["S"]
r0, r1, r2, r3 = rows.T
ok = (rows >= 0).all(1); cc = ok & (mc == col)
static = ok & (S[:, 0] == S[:, 3]).all(axis=(1, 2)) & (S[:, 1] == S[:, 3]).all(axis=(1, 2)) & (S[:, 2] == S[:, 3]).all(axis=(1, 2))
mstill = ok & (r0 == r3) & (r1 == r3) & (r2 == r3) & gr
pitc = (S[:, :, 11, max(0, col - 3):col + 4] == 0).any(axis=(1, 2))
tau = 0.3
A = c3 > tau
print(f"col {col}: states {int(cc.sum())}; falling by row 3..10:", [int((cc & (r2 < r3) & (r3 == r)).sum()) for r in range(3, 11)], "rising:", int((cc & (r2 > r3)).sum()), "static(all cols):", int(static.sum()))
neg = np.maximum.reduce([A[static].mean(0), A[cc & (r2 > r3)].mean(0), A[mstill & cc].mean(0), A[cc & (r2 > r3) & pitc].mean(0) if (cc & (r2 > r3) & pitc).sum() > 20 else 0 * A[static].mean(0),
                         A[ok & (mc != col) & (r2 > r3)].mean(0), A[mstill & (mc != col)].mean(0)])
targets = {"row 9 (above ground)": cc & (r2 < r3) & (r3 == 9), "row 10 touching down": cc & (r2 < r3) & (r3 == 10) & gr, "row 8": cc & (r2 < r3) & (r3 == 8), "row 7": cc & (r2 < r3) & (r3 == 7),
           "row 6": cc & (r2 < r3) & (r3 == 6), "row 5": cc & (r2 < r3) & (r3 == 5)}
def line(k, R, C):
    v = A[:, k, R, C]
    fall = " ".join(f"{v[cc & (r2 < r3) & (r3 == r)].mean():.2f}" for r in range(3, 11))
    return (f" {k:2d}@({R},{C}) | static {v[static].mean():.3f} | stand col{col} gnd {v[mstill & cc & (r3 == 10)].mean():.3f} elev {v[mstill & cc & (r3 < 10)].mean():.3f} | rise {v[cc & (r2 > r3)].mean():.3f} "
            f"| fall rows 3..10: {fall} | other-col rise {v[ok & (mc != col) & (r2 > r3)].mean():.3f} stand {v[mstill & (mc != col)].mean():.3f}")
for tn, tm in targets.items():
    if tm.sum() < 15:
        continue
    pos = A[tm].mean(0)
    score = pos - 3 * neg
    idx = np.argsort(-score.ravel())[:7]
    print(f"\nbest for falling into {tn} (n={int(tm.sum())}):")
    for i in idx:
        k, R, C = np.unravel_index(i, score.shape)
        print(line(k, R, C))
