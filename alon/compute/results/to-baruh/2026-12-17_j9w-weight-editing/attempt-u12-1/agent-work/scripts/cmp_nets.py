"""Greedy actions of two networks on the recorded observations of one call, for given episodes and an x window.
Usage: python cmp_nets.py CALL NET_A.npz NET_B.npz XLO XHI EP [EP ...]"""
import sys
import numpy as np
from util import load_call, valid_rows, obs_for, qh, load_weights, NAMES

call = int(sys.argv[1])
wa, wb = load_weights(sys.argv[2]), load_weights(sys.argv[3])
xlo, xhi = int(sys.argv[4]), int(sys.argv[5])
eps = [int(e) for e in sys.argv[6:]]
res, tr = load_call(call)
rows = valid_rows(tr)
sel = rows[np.isin(tr["episode"][rows], eps) & (tr["x_before"][rows] >= xlo) & (tr["x_before"][rows] < xhi)]
qa, _ = qh(wa, obs_for(tr, sel))
qb, hb = qh(wb, obs_for(tr, sel))
HOLDS_A = np.isin(np.arange(12), [2, 4, 5, 7, 9])
for k, i in enumerate(sel):
    ga, gb = qa[k].argmax(), qb[k].argmax()
    pa = qa[k][HOLDS_A].max() - qa[k][~HOLDS_A].max()
    pb = qb[k][HOLDS_A].max() - qb[k][~HOLDS_A].max()
    flag = "" if ga == gb else "  <-- differs"
    print(f"ep {tr['episode'][i]:2d} s{tr['step'][i]:4d} x {tr['x_before'][i]:5d} rec {NAMES[tr['action'][i]]:6s}"
          f"{'*' if tr['random'][i] else ' '} | A: {NAMES[ga]:6s} ({pa:+.2f})  B: {NAMES[gb]:6s} ({pb:+.2f}) "
          f"h122 {hb[k][122]:5.1f} h1 {hb[k][1]:5.1f}{flag}")
