"""Compact per-episode trajectory in an x range: x:row:col:action per decision.  usage: a64.py CALL X0 X1 [maxlen]"""
import sys
import numpy as np
from common import *
call, x0, x1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
maxlen = int(sys.argv[4]) if len(sys.argv) > 4 else 30
t, r = load_trace(call)
res = {e["episode"]: e for e in r["episodes"]}
for e in range(30):
    idx = np.flatnonzero((t["episode"] == e) & (t["x_before"] >= x0) & (t["x_before"] <= x1))
    if len(idx) == 0: continue
    seq = []
    for i in idx[:maxlen]:
        p = t["picture"][i]; ms = np.argwhere(p == 3)
        if len(ms) == 0:
            seq.append("gone"); continue
        mr, mc = ms[0]
        sup = "g" if (mr + 1 <= 12 and p[mr + 1, mc] == 1) else "a"
        seq.append(f"{t['x_before'][i]}:{mr}{sup}:{ACT[t['action'][i]]}{'*' if t['random'][i] else ''}")
    print(f"ep {e:2d} max {res[e]['max_x']:4d} " + " ".join(seq))
