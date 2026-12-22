"""Pipe-2 / Goomba trap, decision by decision from the take-off before pipe 2 to x=720 or death.
Per decision: x, Mario (row,col), enemy dx on the ground row (cols ahead), action.  usage: a60.py CALL"""
import sys
import numpy as np
from common import *
call = int(sys.argv[1])
t, r = load_trace(call)
res = {e["episode"]: e for e in r["episodes"]}
for e in range(30):
    idx = np.flatnonzero((t["episode"] == e) & (t["x_before"] >= 590) & (t["x_before"] <= 720))
    if len(idx) == 0: continue
    seq = []
    for i in idx[:22]:
        p = t["picture"][i]; ms = np.argwhere(p == 3)
        if len(ms) == 0:
            seq.append("gone"); continue
        mr, mc = ms[0]
        en = [c - mc for c in np.flatnonzero(p[10] == 2)]
        en = [d for d in en if -2 <= d <= 6]
        seq.append(f"{t['x_before'][i]}:{mr}:{'e' + ','.join(str(d) for d in en) if en else '-'}:{ACT[t['action'][i]]}{'*' if t['random'][i] else ''}")
    out = "DIED" if res[e]["max_x"] < 720 else "ok  "
    print(f"ep {e:2d} {out} " + "  ".join(seq))
