"""Mario's path through an x range, one line per episode: python work/xrange.py CALL XLO XHI
each entry: x:row action   (row 10 = on the floor; * = random action)"""
import sys

import numpy as np

from lib import load

SHORT = ["-", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "dn", "up"]
call, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
res, t = load(call)
for r in res["episodes"]:
    m = np.flatnonzero((t["episode"] == r["episode"]) & (t["x_before"] >= lo) & (t["x_before"] <= hi))
    if len(m) == 0:
        continue
    parts = []
    for j in m[:60]:
        rc = np.argwhere(t["picture"][j] == 3)
        row = rc[-1][0] if len(rc) else -1
        parts.append(f"{t['x_before'][j]}:{row}{SHORT[t['action'][j]]}{'*' if t['random'][j] else ''}")
    print(f"ep {r['episode']:2d} ({r['end'][:4]} {r['max_x']:4d}): " + " ".join(parts))
