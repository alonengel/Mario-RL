"""Compact action sequence with x and Qmax: python seq.py CALL EP FROM TO"""
import sys

import numpy as np

from common import NAMES, load_trace

call, ep, a0, a1 = map(int, sys.argv[1:5])
t, _ = load_trace(call)
r = np.flatnonzero(t["episode"] == ep)
out = []
for p in range(a0, min(a1, len(r))):
    i = r[p]
    out.append(f"{p}:{t['x_before'][i]}:{NAMES[t['action'][i]]}{'*' if t['random'][i] else ''}:{t['q'][i].max():.0f}")
for k in range(0, len(out), 8):
    print("  ".join(out[k:k + 8]))
