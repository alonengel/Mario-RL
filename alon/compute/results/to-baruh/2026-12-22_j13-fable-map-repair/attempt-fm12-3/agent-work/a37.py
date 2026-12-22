"""Features for 'Mario (col 7) is coming down just above the ground': newest row 9 or 8, previous frame higher.
Pooled over both traces.  Negative classes: rising after take-off, standing, apex, pits below."""
import sys
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=2, suppress=True)
tau = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
w = load_w()
C3, ROWS, MC, GR, PIT, EN = [], [], [], [], [], []
for call in (0, 1):
    t, r = load_trace(call); d = describe_all(t)
    s, valid = stacks(t)
    keep = np.flatnonzero(valid & (t["step"] < 400) & (d["mr"] >= 0))
    sk = s[keep]
    c3, _ = feats(w, sk)
    def mrow(p):
        ms = np.argwhere(p == 3); return ms[:, 0].max() if len(ms) else -1
    rows = np.array([[mrow(sk[i, f]) for f in range(4)] for i in range(len(sk))])
    C3.append(c3.astype(np.float32)); ROWS.append(rows); MC.append(d["mc"][keep]); GR.append(d["ground"][keep])
    PIT.append((sk[:, :, 11, 4:11] == 0).any(axis=(1, 2)))
    EN.append((sk[:, 3, 8:11, 4:11] == 2).any(axis=(1, 2)))
c3 = np.concatenate(C3); rows = np.concatenate(ROWS); mc = np.concatenate(MC); gr = np.concatenate(GR); pit = np.concatenate(PIT); en = np.concatenate(EN)
np.savez_compressed("work/pool.npz", c3=c3, rows=rows, mc=mc, gr=gr, pit=pit, en=en)
r0, r1, r2, r3 = rows.T
ok = (rows >= 0).all(1)
c7 = ok & (mc == 7)
cls = {
 "F9 (r3=9,r2<9)": c7 & (r3 == 9) & (r2 < 9), "F8 (r3=8,r2<8)": c7 & (r3 == 8) & (r2 < 8), "F7": c7 & (r3 == 7) & (r2 < 7),
 "L1": c7 & (r3 == 10) & gr & (r2 < 10), "L2": c7 & (r3 == 10) & gr & (r2 == 10) & (r1 < 10),
 "S": c7 & (r3 == 10) & gr & (r2 == 10) & (r1 == 10) & (r0 == 10),
 "R9 (r3=9,r2=10)": c7 & (r3 == 9) & (r2 == 10), "R8 (r3=8,r2>8)": c7 & (r3 == 8) & (r2 > 8), "R7": c7 & (r3 == 7) & (r2 > 7), "R<=6": c7 & (r3 <= 6) & (r2 > r3),
 "same row 8-9 (r2=r3)": c7 & (r3 >= 8) & (r3 <= 9) & (r2 == r3), "air<=7 not rising": c7 & (r3 <= 7) & (r2 <= r3),
 "other col": ok & (mc != 7),
}
print({k: int(v.sum()) for k, v in cls.items()})
A = c3 > tau
P = {n: A[m].mean(0) for n, m in cls.items()}
negs = ["S", "R9 (r3=9,r2=10)", "R8 (r3=8,r2>8)", "R7", "R<=6", "other col"]
neg = np.max([P[n] for n in negs], 0)
for target in ("F9 (r3=9,r2<9)", "F8 (r3=8,r2<8)"):
    score = P[target] - 2 * neg
    mask = np.full(score.shape, -9.0); mask[:, 2:7, 2:6] = score[:, 2:7, 2:6]
    idx = np.argsort(-mask.ravel())[:20]
    print(f"\nbest for {target} (tau {tau}):  feature | " + " ".join(f"{n[:9]:>9s}" for n in P))
    for i in idx:
        k, R, C = np.unravel_index(i, mask.shape)
        print(f" ch {k:2d} ({R},{C}) | " + " ".join(f"{P[n][k, R, C]:9.2f}" for n in P))
