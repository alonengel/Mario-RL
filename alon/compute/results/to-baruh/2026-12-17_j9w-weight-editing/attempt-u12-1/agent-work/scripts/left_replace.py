"""When the recorded greedy action is a left action (playing mode, max Q >= 5), what is the best non-left action,
and by how much does the left action lead? Usage: python left_replace.py CALL [CALL ...]"""
import sys
import numpy as np
from util import load_call, NAMES

LEFT = [6, 7, 8, 9]
NONLEFT = [0, 1, 2, 3, 4, 5, 10, 11]
for call in map(int, sys.argv[1:]):
    res, tr = load_call(call)
    z = dict(np.load(f"work/analysis/state/state_{call:03d}.npz"))
    q, rnd = tr["q"], tr["random"]
    g = q.argmax(1)
    play = (q.max(1) >= 5) & ~rnd
    m = play & np.isin(g, LEFT)
    best_nl = np.array(NONLEFT)[q[:, NONLEFT].argmax(1)]
    lead = q.max(1) - q[:, NONLEFT].max(1)
    air = z["airborne"].astype(bool)
    print(f"call {call}: playing {play.sum()}, greedy left {m.sum()} (air {(m & air).sum()}, ground {(m & ~air).sum()})")
    for where, mm in (("air", m & air), ("ground", m & ~air)):
        rep = {NAMES[a]: int((best_nl[mm] == a).sum()) for a in NONLEFT if (best_nl[mm] == a).any()}
        print(f"  {where:6s} replacement: {rep}  lead quantiles 50/90/99: {np.quantile(lead[mm], [0.5, 0.9, 0.99]).round(2) if mm.any() else '-'}")
    # A-status of replacement vs the left action
    holdsA = np.isin(np.arange(12), [2, 4, 5, 7, 9])
    print(f"  left action holds A: {holdsA[g[m]].sum()}/{m.sum()}; replacement holds A: {holdsA[best_nl[m]].sum()}/{m.sum()}")
