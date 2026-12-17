"""Print full Q vectors for a range of decisions: python qrows.py CALL EP FROM TO"""
import sys

import numpy as np

from common import NAMES, load_trace

call, ep, a0, a1 = map(int, sys.argv[1:5])
t, _ = load_trace(call)
r = np.flatnonzero(t["episode"] == ep)
print("pos    x  act       " + " ".join(f"{n:>6s}" for n in NAMES) + " | RAB-RB  RA-R  A-noop")
for p in range(a0, min(a1, len(r))):
    i = r[p]
    q = t["q"][i]
    qc = q - q.max()
    print(f"{p:3d} {t['x_before'][i]:4d}  {NAMES[t['action'][i]]:6s}{'*' if t['random'][i] else ' '}  "
          + " ".join(f"{v:6.2f}" for v in qc) + f" | {q[4] - q[3]:6.2f} {q[2] - q[1]:6.2f} {q[5] - q[0]:6.2f}   max={q.max():.2f}")
