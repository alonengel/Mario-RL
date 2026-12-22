"""Landing at ground level (Mario newest row 10): which conv3 features (cells R=4..6) tell 'he was higher 1 or 2 frames ago'?
Classes by the rows of the 4 frames (oldest..newest), Mario col given."""
import sys
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=2, suppress=True)
col = int(sys.argv[1]) if len(sys.argv) > 1 else 7
tau = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
z = np.load("work/c3_base.npz"); c3, rows, keepidx = z["c3"], z["rows"], z["keep"]
L = np.load("work/labels_base.npz"); ok = L["ok"]
t, _ = load_trace(0); d = describe_all(t)
mc = d["mc"][keepidx]; gr = d["ground"][keepidx]
r0, r1, r2, r3 = rows.T
at10 = ok & (r3 == 10) & (mc == col) & gr
cls = {
 "L1 landing now (r2<10)": at10 & (r2 < 10),
 "L2 landed 1 ago (r2=10,r1<10)": at10 & (r2 == 10) & (r1 < 10),
 "L3 landed 2 ago (r1=10,r0<10)": at10 & (r2 == 10) & (r1 == 10) & (r0 < 10),
 "S still (all 10)": at10 & (r2 == 10) & (r1 == 10) & (r0 == 10),
}
other = {
 "air rows<=8": ok & (r3 <= 8) & (mc == col),
 "row 9 rising": ok & (r3 == 9) & (r2 == 10) & (mc == col),
 "row 9 falling": ok & (r3 == 9) & (r2 < 9) & (mc == col),
 "row 9 other": ok & (r3 == 9) & (r2 == 9) & (mc == col),
 "Mario other col": ok & (mc != col),
}
A = c3 > tau
print(f"Mario col {col}, tau {tau}")
for n, m in {**cls, **other}.items():
    print(f"  {n:32s} n={int(m.sum())}")
P = {n: A[m].mean(0) for n, m in {**cls, **other}.items() if m.sum() >= 5}
pos = np.minimum(P["L1 landing now (r2<10)"], P["L2 landed 1 ago (r2=10,r1<10)"])
negs = [n for n in P if n not in ("L1 landing now (r2<10)", "L2 landed 1 ago (r2=10,r1<10)", "L3 landed 2 ago (r1=10,r0<10)", "row 9 falling")]
neg = np.max([P[n] for n in negs], 0)
score = pos - neg
idx = np.argsort(-score.ravel())[:30]
names = list(P)
print("feature | " + " | ".join(n[:12] for n in names))
for i in idx:
    k, R, C = np.unravel_index(i, score.shape)
    print(f" ch {k:2d} ({R},{C}) | " + " ".join(f"{P[n][k, R, C]:.2f}" for n in names))
# also: best for L1 alone and L2 alone
for target in ("L1 landing now (r2<10)", "L2 landed 1 ago (r2=10,r1<10)"):
    score = P[target] - neg
    idx = np.argsort(-score.ravel())[:12]
    print(f"\nbest for {target} alone:")
    for i in idx:
        k, R, C = np.unravel_index(i, score.shape)
        print(f" ch {k:2d} ({R},{C}) | " + " ".join(f"{P[n][k, R, C]:.2f}" for n in names))
