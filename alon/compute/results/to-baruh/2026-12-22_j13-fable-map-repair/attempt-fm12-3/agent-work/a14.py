"""Hidden units as detectors of rising / falling / ground-still: exact AUC and threshold tables."""
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/c3_base.npz"); keepidx = z["keep"]
L = np.load("work/labels_base.npz")
fall, rise, sg, sa, ok = L["fall"], L["rise"], L["sg"], L["sa"], L["ok"]
t, r = load_trace(0)
w = load_w()
H = t["hidden"][keepidx]
W8 = w["8.weight"]
J = [2, 4, 5, 7, 9]; NJ = [0, 1, 3, 6, 8, 10, 11]
cj = W8[J].mean(0) - W8[NJ].mean(0)

def auc(a, b):
    x = np.concatenate([a, b]); o = np.argsort(x, kind="mergesort"); rk = np.empty(len(x)); xs = x[o]
    # average ranks for ties
    i = 0; n = len(xs)
    bounds = np.flatnonzero(np.diff(xs) != 0) + 1
    starts = np.concatenate([[0], bounds]); ends = np.concatenate([bounds, [n]])
    for s_, e_ in zip(starts, ends):
        rk[o[s_:e_]] = 0.5 * (s_ + e_ - 1) + 1
    return (rk[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))

act = np.flatnonzero((H > 0).mean(0) > 0.005)
for name, pos in [("rise", rise), ("fall", fall), ("still-ground", sg)]:
    neg = ok & ~pos
    res = [(auc(H[pos, u], H[neg, u]), u) for u in act]
    res.sort()
    print(f"\n{name}: best positive units")
    for a, u in res[::-1][:8]:
        print(f"  unit {u:3d} auc {a:.3f} cj {cj[u]:+.2f} | frac>0: fall {(H[fall, u] > 0).mean():.2f} rise {(H[rise, u] > 0).mean():.2f} still-ground {(H[sg, u] > 0).mean():.2f} still-air {(H[sa, u] > 0).mean():.2f}"
              f" | mean: {H[fall, u].mean():.2f} {H[rise, u].mean():.2f} {H[sg, u].mean():.2f} {H[sa, u].mean():.2f}")
    print(f"{name}: best negative units")
    for a, u in res[:8]:
        print(f"  unit {u:3d} auc {a:.3f} cj {cj[u]:+.2f} | frac>0: fall {(H[fall, u] > 0).mean():.2f} rise {(H[rise, u] > 0).mean():.2f} still-ground {(H[sg, u] > 0).mean():.2f} still-air {(H[sa, u] > 0).mean():.2f}"
              f" | mean: {H[fall, u].mean():.2f} {H[rise, u].mean():.2f} {H[sg, u].mean():.2f} {H[sa, u].mean():.2f}")
