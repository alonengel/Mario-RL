"""Coming down just above the ground with an enemy close ahead (cols 7-8): which conv3 features still signal the fall
when the current 'low' unit is silent?  Pool of calls 3-7."""
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
w = load_w()
SS = []
for call in (3, 4, 5, 6, 7):
    t, r = load_trace(call)
    s, valid = stacks(t)
    SS.append(s[np.flatnonzero(valid & (t["step"] < 450))])
S = np.concatenate(SS); del SS
keep = np.array([all((S[i, f] == 3).sum() == 1 for f in range(4)) for i in range(len(S))])
S = S[keep]
pos = np.array([[np.argwhere(S[i, f] == 3)[0] for f in range(4)] for i in range(len(S))])   # (N,4,2)
r0, r1, r2, r3 = pos[:, :, 0].T; mc = pos[:, 3, 1]
P = S[:, 3]
en = np.array([any(P[i][rr, c] == 2 for rr in (9, 10) for c in range(mc[i] + 1, min(16, mc[i] + 4))) for i in range(len(S))])
gr = np.array([(r3[i] + 1 <= 12 and P[i][r3[i] + 1, mc[i]] == 1) for i in range(len(S))])
c3 = np.concatenate([feats(w, S[a:a + 5000])[0] for a in range(0, len(S), 5000)])
low = np.maximum(c3[:, 11, 5, 3] + c3[:, 11, 5, 4] + 0.5 * c3[:, 42, 5, 4] - 0.7, 0)
c78 = (mc == 7) | (mc == 8)
static = (S[:, 0] == S[:, 3]).all(axis=(1, 2)) & (S[:, 2] == S[:, 3]).all(axis=(1, 2))
target = c78 & (r2 < r3) & (r3 == 9) & en
miss = target & (low <= 0)
print("coming down row 9 with enemy within 3 (cols 7-8):", int(target.sum()), "| low unit silent in", int(miss.sum()))
tau = 0.3
A = c3 > tau
neg = np.maximum.reduce([A[c78 & (r2 > r3)].mean(0), A[c78 & gr & (r3 == 10) & (r2 == 10) & (r1 == 10)].mean(0), A[c78 & gr & (r3 == 10) & (r2 == 10) & (r1 == 10) & en].mean(0), A[static].mean(0),
                         A[c78 & gr & (r3 < 10) & (r2 == r3)].mean(0)])
pos_all = A[target].mean(0); pos_miss = A[miss].mean(0)
score = pos_miss - 3 * neg
idx = np.argsort(-score.ravel())[:14]
print("feature | P(active) in the missed cases | in all 'row 9 + enemy' cases | row 9 no enemy | touch-down + enemy | max false alarm (rising / standing / standing+enemy / static / elevated)")
for i in idx:
    k, R, C = np.unravel_index(i, score.shape)
    v = A[:, k, R, C]
    print(f"   {k:2d}@({R},{C}) | {pos_miss[k, R, C]:.2f} | {pos_all[k, R, C]:.2f} | {v[c78 & (r2 < r3) & (r3 == 9) & ~en].mean():.2f} | {v[c78 & (r2 < r3) & (r3 == 10) & en].mean():.2f} | {neg[k, R, C]:.3f}")
