"""Largest lead of a left action over the best non-left action, over all recorded decisions of calls 0-2,
recomputed for a given network. Usage: python left_lead_max.py WEIGHTS.npz"""
import sys
import numpy as np
from util import load_call, valid_rows, obs_for, qh, load_weights

w = load_weights(sys.argv[1])
LEFT, NONLEFT = [6, 7, 8, 9], [0, 1, 2, 3, 4, 5, 10, 11]
for call in (0, 1, 2):
    res, tr = load_call(call)
    rows = valid_rows(tr)
    q, _ = qh(w, obs_for(tr, rows))
    lead = q[:, LEFT].max(1) - q[:, NONLEFT].max(1)
    play = q.max(1) >= 5
    print(f"call {call}: rows {len(rows)}; greedy-left rows {int((lead > 0).sum())}; "
          f"max lead (all) {lead.max():.2f}; max lead (playing) {lead[play].max():.2f}; "
          f"q99.9 playing {np.quantile(lead[play], 0.999):.2f}")
