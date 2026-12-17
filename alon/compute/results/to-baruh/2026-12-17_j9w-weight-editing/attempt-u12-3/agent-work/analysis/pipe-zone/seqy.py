"""Compact per-decision sequence with Mario's top row (picture row; ~67 = standing on ground, smaller = higher).
python work/analysis/pipe-zone/seqy.py EP FROM TO
token: pos:x:action[*=random][^=fresh A press]:Qmax:top"""
import sys

import numpy as np

from pz import HAS_A, HERE, SHORT, load_trace

e, a0, a1 = map(int, sys.argv[1:4])
t, _ = load_trace(0)
mp = np.load(HERE / "mario_pos.npz")
rows = np.flatnonzero(t["episode"] == e)
out = []
for p in range(a0, min(a1, len(rows))):
    i = rows[p]
    a = int(t["action"][i])
    fresh = HAS_A[a] and (p == 0 or not HAS_A[int(t["action"][rows[p - 1]])])
    top = mp["top"][i]
    out.append(f"{p}:{t['x_before'][i]}:{SHORT[a]}{'*' if t['random'][i] else ''}{'^' if fresh else ''}"
               f":{t['q'][i].max():.0f}:{'?' if not np.isfinite(top) else int(top)}")
for k in range(0, len(out), 8):
    print("  ".join(out[k:k + 8]))
