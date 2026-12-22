"""Channel-level view: global spatial sums of each conv3 channel vs. fall / rise / still (still split ground / air)."""
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/c3_base.npz")
c3, rows, keepidx = z["c3"], z["rows"], z["keep"]
t, r = load_trace(0)
d = describe_all(t)
gr = d["ground"][keepidx]
ok = (rows >= 0).all(1)
d32 = rows[:, 3] - rows[:, 2]; d31 = rows[:, 3] - rows[:, 1]; d30 = rows[:, 3] - rows[:, 0]
fall = ok & ((d32 > 0) | (d31 > 0))
rise = ok & ((d32 < 0) | (d31 < 0)) & ~fall
still = ok & (d32 == 0) & (d31 == 0)
sg = still & gr; sa = still & ~gr
print("fall", fall.sum(), "rise", rise.sum(), "still-ground", sg.sum(), "still-air", sa.sum())
S = c3.sum(axis=(2, 3))

def auc(a, b):
    """P(a > b) + 0.5 P(a == b), exact."""
    x = np.concatenate([a, b]); o = np.argsort(x, kind="mergesort"); rk = np.empty(len(x));
    xs = x[o]; i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        rk[o[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    return (rk[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))

print("ch | mean sum: fall rise still-ground still-air | AUC fall-vs-rest, rise-vs-rest")
tab = []
for k in range(64):
    tab.append((k, S[fall, k].mean(), S[rise, k].mean(), S[sg, k].mean(), S[sa, k].mean(), auc(S[fall, k], S[ok & ~fall, k]), auc(S[rise, k], S[ok & ~rise, k])))
for x in sorted(tab, key=lambda x: -x[5]):
    print("ch %2d | %5.2f %5.2f %5.2f %5.2f | auc fall %.3f rise %.3f" % x)
np.savez("work/labels_base.npz", fall=fall, rise=rise, sg=sg, sa=sa, ok=ok, gr=gr)
