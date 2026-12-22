"""Rank statistics: which hidden units separate air / rising / ground states? (baseline trace)"""
import numpy as np

from feat import labels
from lib import load

np.set_printoptions(linewidth=240, precision=2, suppress=True)
res, t = load(0)
w = dict(np.load("base.npz"))
W8 = w["8.weight"]
L = labels(t)
h = t["hidden"]
stuck = np.isin(t["episode"], [17, 19]) & (t["step"] > 300)
ok = L["ok"] & ~stuck
ground = ok & L["below"] & (L["drow"] >= 0)
rise = ok & (L["drow"] < 0)
airfall = ok & ~L["below"] & (L["drow"] >= 0)


def auc(pos, neg):
    """P(activation in pos > activation in neg) + 0.5 P(equal), per unit"""
    out = np.zeros(h.shape[1])
    for u in range(h.shape[1]):
        a, b = h[pos, u], h[neg, u]
        allv = np.concatenate([a, b])
        order = np.argsort(allv, kind="stable")
        ranks = np.empty(len(allv))
        # average ranks for ties
        sv = allv[order]
        i = 0
        while i < len(sv):
            j = i
            while j + 1 < len(sv) and sv[j + 1] == sv[i]:
                j += 1
            ranks[order[i:j + 1]] = (i + j) / 2 + 1
            i = j + 1
        out[u] = (ranks[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))
    return out


act = h[ok].max(0) > 0.5
for title, pos, neg in (("AIR not rising vs GROUND", airfall, ground), ("AIR not rising vs RISING", airfall, rise),
                        ("RISING vs GROUND", rise, ground), ("RISING vs AIR not rising", rise, airfall)):
    a = auc(pos, neg)
    a[~act] = 0.5
    print(title, " n", pos.sum(), neg.sum())
    for u in np.argsort(-a)[:10]:
        print(f"  unit {u:3d} auc {a[u]:.3f}  pos: on {np.mean(h[pos, u] > 0.05):.2f} mean {h[pos, u].mean():6.2f} p10 {np.percentile(h[pos, u], 10):5.2f} | neg: on {np.mean(h[neg, u] > 0.05):.2f} mean {h[neg, u].mean():6.2f} p90 {np.percentile(h[neg, u], 90):5.2f}")
    for u in np.argsort(a)[:6]:
        print(f"  (reverse) unit {u:3d} auc {a[u]:.3f}  pos: on {np.mean(h[pos, u] > 0.05):.2f} mean {h[pos, u].mean():6.2f} | neg: on {np.mean(h[neg, u] > 0.05):.2f} mean {h[neg, u].mean():6.2f}")
