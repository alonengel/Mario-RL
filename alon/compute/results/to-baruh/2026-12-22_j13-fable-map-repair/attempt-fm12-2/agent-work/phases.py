"""Offline: how often would an edited head press A in each phase of a jump? (recorded baseline states, no game)"""
import sys

import numpy as np

from conv import conv_feats, head, trace_stacks
from feat import labels
from lib import load

np.set_printoptions(linewidth=220, precision=2, suppress=True)
_cache = {}


def setup(call=0):
    if call in _cache:
        return _cache[call]
    base = dict(np.load("base.npz"))
    res, t = load(call)
    st, valid = trace_stacks(t)
    f = conv_feats(base, st)
    L = labels(t)
    ep = t["episode"]
    n = len(ep)
    drow, below = L["drow"], L["below"]
    since = np.full(n, -1)
    rk = np.full(n, -1)
    k = -1
    j = -1
    for i in range(n):
        if i > 0 and ep[i] != ep[i - 1]:
            k, j = -1, -1
        if drow[i] < 0:
            k = 0
            j += 1
            rk[i] = j
        else:
            if k >= 0:
                k += 1
                if below[i] and drow[i] == 0:
                    k = -1
            if below[i] or drow[i] > 0:
                j = -1
        since[i] = k
    stand = (since == -1) & below
    prel = np.zeros(n, bool)   # in the air now, standing at the next decision
    prel[:-1] = ~below[:-1] & stand[1:] & (ep[1:] == ep[:-1])
    prel2 = np.zeros(n, bool)  # in the air now, standing two decisions later
    prel2[:-2] = ~below[:-2] & stand[2:] & (ep[2:] == ep[:-2])
    _cache[call] = (f, valid, L, since, rk, stand, prel, prel2, t)
    return _cache[call]


def phases(wnew, call=0, title=""):
    f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
    q, h = head(wnew, f)
    a = q.argmax(1)
    isA = np.isin(a, [2, 4, 5, 7, 9])
    left = np.isin(a, [6, 7, 8, 9])
    non = (t["hidden"] > 0.05).sum(1)
    ok = valid & L["ok"] & (non >= 20)
    out = []
    for name, m in (("rise #0", rk == 0), ("rise #1", rk == 1), ("rise #2", rk == 2), ("rise #3", rk == 3), ("rise #4+", rk >= 4),
                    ("after rise 1-2", (since >= 1) & (since <= 2)), ("after rise 3+", since >= 3),
                    ("air, lands in 2", prel2), ("air, lands next", prel),
                    ("standing", stand), ("standing enemy<=2", stand & (L["edist"] <= 2)), ("standing enemy 3-4", stand & (L["edist"] >= 3) & (L["edist"] <= 4)),
                    ("standing nothing<=6", stand & (L["edist"] > 6))):
        mm = m & ok
        out.append(f"{name} {isA[mm].mean():.2f}")
    hold4 = None
    print(f"{title:28s} A-rate: " + " | ".join(out) + f" | left(all awake) {left[ok].mean():.2f}")


if __name__ == "__main__":
    phases(dict(np.load(sys.argv[1])), title=sys.argv[1])
