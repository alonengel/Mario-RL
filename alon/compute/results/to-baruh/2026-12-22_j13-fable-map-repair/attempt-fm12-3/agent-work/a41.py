"""General 'Mario (col 7) is coming down' unit for any height: candidate feature sets evaluated by Mario row and motion.
Pooled over calls 0,1,2."""
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=2, suppress=True)
w = load_w()
C3, ROWS, MC, GR = [], [], [], []
for call in (0, 1, 2):
    t, r = load_trace(call); d = describe_all(t)
    s, valid = stacks(t)
    keep = np.flatnonzero(valid & (t["step"] < 400) & (d["mr"] >= 0))
    sk = s[keep]
    c3, _ = feats(w, sk)
    def mrow(p):
        ms = np.argwhere(p == 3); return ms[:, 0].max() if len(ms) else -1
    rows = np.array([[mrow(sk[i, f]) for f in range(4)] for i in range(len(sk))])
    C3.append(c3.astype(np.float32)); ROWS.append(rows); MC.append(d["mc"][keep]); GR.append(d["ground"][keep])
c3 = np.concatenate(C3); rows = np.concatenate(ROWS); mc = np.concatenate(MC); gr = np.concatenate(GR)
np.savez_compressed("work/pool3.npz", c3=c3, rows=rows, mc=mc, gr=gr)
r0, r1, r2, r3 = rows.T
ok = (rows >= 0).all(1); c7 = ok & (mc == 7)
def f(ch, R, C): return c3[:, ch, R, C]
sets = {
 "G63 = sum_R 63@(R,4), R=0..3": sum(f(63, R, 4) for R in range(4)),
 "G8  = sum_R 8@(R,3), R=0..3": sum(f(8, R, 3) for R in range(4)),
 "G61 = sum_R 61@(R,3), R=0..3": sum(f(61, R, 3) for R in range(4)),
 "G20 = sum_R 20@(R,4), R=0..3": sum(f(20, R, 4) for R in range(4)),
 "G35 = sum_R 35@(R,3), R=0..3": sum(f(35, R, 3) for R in range(4)),
 "G46 = sum_R 46@(R,4), R=0..3": sum(f(46, R, 4) for R in range(4)),
}
sets["GEN = G63+G8+G61+G20"] = sets["G63 = sum_R 63@(R,4), R=0..3"] + sets["G8  = sum_R 8@(R,3), R=0..3"] + sets["G61 = sum_R 61@(R,3), R=0..3"] + sets["G20 = sum_R 20@(R,4), R=0..3"]
for name, v in sets.items():
    print(f"\n{name}:   P(v>1) [P(v>2)] by Mario newest row 2..10")
    for cn, m in [("falling (r2<r3)", c7 & (r2 < r3)), ("rising (r2>r3)", c7 & (r2 > r3)), ("same row, in air", c7 & (r2 == r3) & ~gr), ("standing still (3 frames)", c7 & gr & (r2 == r3) & (r1 == r3)),
                  ("just landed (r2==r3, r1<r3, ground)", c7 & gr & (r2 == r3) & (r1 < r3))]:
        line = []
        for r in range(2, 11):
            mm = m & (r3 == r)
            line.append(f"{np.mean(v[mm] > 1):.2f}[{np.mean(v[mm] > 2):.2f}]n{int(mm.sum())}" if mm.sum() >= 8 else "   -   ")
        print(f"   {cn:36s} " + " ".join(line))
    for cn, m in [("other col falling", ok & (mc != 7) & (r2 < r3)), ("other col rising", ok & (mc != 7) & (r2 > r3)), ("other col standing", ok & (mc != 7) & gr & (r2 == r3) & (r1 == r3))]:
        print(f"   {cn:36s} P(>1) {np.mean(v[m] > 1):.2f} P(>2) {np.mean(v[m] > 2):.2f} n {int(m.sum())}")
