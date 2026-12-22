"""Compact timeline of an episode: python work/epview.py CALL EP [FROM] [TO]"""
import sys

import numpy as np

from lib import ACT, load

res, t = load(sys.argv[1])
e = int(sys.argv[2])
m = np.flatnonzero(t["episode"] == e)
lo = int(sys.argv[3]) if len(sys.argv) > 3 else 0
hi = int(sys.argv[4]) if len(sys.argv) > 4 else 10**9
line = []
for j in m:
    s = t["step"][j]
    if not lo <= s < hi:
        continue
    pic = t["picture"][j]
    rc = np.argwhere(pic == 3)
    pos = f"r{rc[-1][0]}c{rc[-1][1]}" if len(rc) else "gone"
    line.append(f"s{s} x{t['x_before'][j]} {pos} {ACT[t['action'][j]]}{'*' if t['random'][j] else ''} q{t['q'][j].max():.0f}")
for i in range(0, len(line), 6):
    print(" | ".join(f"{v:<30s}" for v in line[i:i + 6]))
