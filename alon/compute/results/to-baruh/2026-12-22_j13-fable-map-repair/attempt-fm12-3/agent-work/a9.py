"""Mario-local conv3 features: which (channel, offset) separates falling / rising / still?"""
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/c3_base.npz")
c3, rows, keepidx = z["c3"], z["rows"], z["keep"]
t, r = load_trace(0)
pics = t["picture"][keepidx]
N = len(c3)
mc = np.array([(np.argwhere(p == 3)[:, 1].max() if (p == 3).any() else -1) for p in pics])
mr = rows[:, 3]
ok = (rows >= 0).all(1)
d32 = rows[:, 3] - rows[:, 2]; d31 = rows[:, 3] - rows[:, 1]
fall = ok & ((d32 > 0) | (d31 > 0))
rise = ok & ((d32 < 0) | (d31 < 0)) & ~fall
still = ok & (d32 == 0) & (d31 == 0)
R = (mr + 1) // 2; C = (mc + 1) // 2
pad = np.zeros((N, 64, 9, 10), np.float32); pad[:, :, 1:8, 1:9] = c3
loc = np.zeros((N, 3, 3, 64), np.float32)
for i in range(N):
    if ok[i]:
        loc[i] = pad[i, :, R[i]:R[i] + 3, C[i]:C[i] + 3].transpose(1, 2, 0)
res = []
for dr in range(3):
    for dc in range(3):
        for k in range(64):
            a = loc[:, dr, dc, k]
            f, rs, st = a[fall], a[rise], a[still]
            nf = a[ok & ~fall]
            dp = (f.mean() - nf.mean()) / (np.sqrt(0.5 * (f.var() + nf.var())) + 1e-6)
            res.append((dp, dr - 1, dc - 1, k, f.mean(), rs.mean(), st.mean(), (f > 0).mean(), (rs > 0).mean(), (st > 0).mean()))
res.sort(key=lambda x: -x[0])
print("top fall-selective local features (offset dR,dC relative to Mario's conv3 cell):")
for x in res[:25]:
    print("  d' %+.2f off (%+d,%+d) ch %2d | mean fall %.2f rise %.2f still %.2f | active fall %.2f rise %.2f still %.2f" % x)
print("most fall-negative:")
for x in res[-10:]:
    print("  d' %+.2f off (%+d,%+d) ch %2d | mean fall %.2f rise %.2f still %.2f | active fall %.2f rise %.2f still %.2f" % x)
# same for rising
res2 = []
for dr in range(3):
    for dc in range(3):
        for k in range(64):
            a = loc[:, dr, dc, k]
            f, nf = a[rise], a[ok & ~rise]
            dp = (f.mean() - nf.mean()) / (np.sqrt(0.5 * (f.var() + nf.var())) + 1e-6)
            res2.append((dp, dr - 1, dc - 1, k, a[fall].mean(), f.mean(), a[still].mean(), (a[fall] > 0).mean(), (f > 0).mean(), (a[still] > 0).mean()))
res2.sort(key=lambda x: -x[0])
print("top rise-selective local features:")
for x in res2[:15]:
    print("  d' %+.2f off (%+d,%+d) ch %2d | mean fall %.2f rise %.2f still %.2f | active fall %.2f rise %.2f still %.2f" % x)
