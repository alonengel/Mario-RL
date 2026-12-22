"""Last decisions before each death in a call: x, Mario (row,col), enemy offsets on rows 9-10, action, release-unit activity.  usage: a74.py CALL"""
import sys
import numpy as np
from common import *
call = int(sys.argv[1])
t, r = load_trace(call)
H = t["hidden"]
for e in r["episodes"]:
    if e["end"] != "died": continue
    idx = np.flatnonzero(t["episode"] == e["episode"])[-9:]
    seq = []
    for i in idx:
        p = t["picture"][i]; ms = np.argwhere(p == 3)
        if len(ms) == 0:
            seq.append("gone"); continue
        mr, mc = ms[0]
        sup = "g" if (mr + 1 <= 12 and p[mr + 1, mc] == 1) else "a"
        en = sorted(set(int(c - mc) for rr in (8, 9, 10) for c in np.flatnonzero(p[rr] == 2) if -2 <= c - mc <= 5))
        seq.append(f"{t['x_before'][i]}:{mr}{sup}c{mc}:e{en}:{ACT[t['action'][i]]}{'*' if t['random'][i] else ''}:L{H[i, 0]:.1f}")
    print(f"ep {e['episode']:2d} max {e['max_x']:4d} | " + "  ".join(seq))
