"""Where a hidden unit of a network is active on the recorded observations of a call, and whether it decides the
greedy action (removing its 9.weight contribution changes the argmax).
Usage: python unit_fires.py CALL WEIGHTS.npz UNIT [UNIT ...]"""
import sys
import numpy as np
from util import load_call, valid_rows, obs_for, qh, load_weights, NAMES

call, wpath = int(sys.argv[1]), sys.argv[2]
units = [int(u) for u in sys.argv[3:]]
w = load_weights(wpath)
res, tr = load_call(call)
rows = valid_rows(tr)
q, h = qh(w, obs_for(tr, rows))
W9 = w["9.weight"].astype(np.float64)
for u in units:
    act = h[:, u] > 0
    q_wo = q - np.outer(h[:, u], W9[:, u])
    decides = act & (q.argmax(1) != q_wo.argmax(1))
    print(f"unit {u}: active on {act.sum()} rows; decides {decides.sum()}")
    for k in np.flatnonzero(act):
        i = rows[k]
        print(f"   ep {tr['episode'][i]:2d} s{tr['step'][i]:4d} x {tr['x_before'][i]:5d} h {h[k, u]:6.2f} "
              f"greedy {NAMES[q[k].argmax()]:6s} without {NAMES[q_wo[k].argmax()]:6s}"
              f"{'  <-- decides' if decides[k] else ''}{'  [random row]' if tr['random'][i] else ''}")
