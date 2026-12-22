"""Design E detail: P(A) by Mario row in fast-rise states; examples of missed fast-rise states."""
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/c3_base.npz"); rows, keepidx = z["rows"], z["keep"]
L = np.load("work/labels_base.npz"); fall, rise, sg, sa, ok = L["fall"], L["rise"], L["sg"], L["sa"], L["ok"]
t, _ = load_trace(0); w = load_w(); d = describe_all(t)
H = t["hidden"][keepidx]; Q = t["q"][keepidx]
s, valid = stacks(t); sk = s[keepidx]
dk = {k: v[keepidx] for k, v in d.items()}
mr = rows[:, 3]; d32 = rows[:, 3] - rows[:, 2]; d31 = rows[:, 3] - rows[:, 1]
J = [2, 4, 5, 7, 9]; NJ = [0, 1, 3, 6, 8, 10, 11]
E = {503: .6, 113: .6, 277: .6, 254: .4, 289: .4, 402: .3, 318: .3, 469: .15, 95: .15, 158: .15}
bonus = np.zeros(len(H), np.float32)
for u, k in E.items():
    bonus += k * H[:, u]
JCmax = Q[:, J].max(1) - Q[:, NJ].max(1)
rf = ok & (d32 < 0)
print("fast-rise states by Mario row: n, P(A) baseline, P(A) design E, median bonus, p10 bonus")
for r in range(2, 10):
    m = rf & (mr == r)
    print(f" row {r}: n={m.sum():4d} base {np.mean(JCmax[m] > 0):.2f} E {np.mean(JCmax[m] + bonus[m] > 0):.2f} bonus p50 {np.percentile(bonus[m], 50):5.1f} p10 {np.percentile(bonus[m], 10):5.1f}")
miss = np.flatnonzero(rf & (JCmax + bonus <= 0))
print("missed fast-rise states:", len(miss), " of ", rf.sum())
print("by col:", np.bincount(dk["mc"][miss], minlength=12))
rng = np.random.default_rng(1)
for i in rng.choice(miss, 6, replace=False):
    print(f"\nstate idx {keepidx[i]} ep {t['episode'][keepidx[i]]} step {t['step'][keepidx[i]]} x {t['x_before'][keepidx[i]]} JCmax {JCmax[i]:.2f} bonus {bonus[i]:.2f} rows {rows[i]}")
    print(show_side([sk[i, f] for f in range(4)]))
