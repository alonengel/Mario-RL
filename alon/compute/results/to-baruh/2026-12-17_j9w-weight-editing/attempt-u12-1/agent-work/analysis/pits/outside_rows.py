"""List the rows (both calls) where unit U exceeds T outside an x window, with the jump phase: feet row, dy,
A-run, action, a_pref, and whether the next feet rows go up or down (ascending / descending / apex).
Usage: python outside_rows.py U T XLO XHI"""
import sys
import numpy as np
from pitlib import load, SHORT

u, T, xlo, xhi = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
n = 0
for call in (0, 1):
    res, tr, z = load(call)
    h = tr["hidden"][:, u].astype(np.float32)
    xb = tr["x_before"]
    rb = z["mario_row_bottom"]
    sel = np.flatnonzero((h > T) & ((xb < xlo) | (xb > xhi)))
    for i in sel:
        nxt = rb[i + 1] if i + 1 < len(rb) and tr["episode"][i + 1] == tr["episode"][i] else -1
        prv = rb[i - 1] if i > 0 and tr["episode"][i - 1] == tr["episode"][i] else -1
        ph = "?"
        if prv >= 0 and nxt >= 0 and rb[i] >= 0:
            ph = "up" if nxt < rb[i] - 1 else ("down" if nxt > rb[i] + 1 else "apex/flat")
        print(f"c{call} ep{tr['episode'][i]:3d} s{tr['step'][i]:4d} x {xb[i]:5d} feet {prv:3d}->{rb[i]:3d}->{nxt:3d} {ph:9s} "
              f"a_run {z['a_run'][i]:3d} act {SHORT[tr['action'][i]]:4s}{'*' if tr['random'][i] else ' '} a_pref {z['a_pref'][i]:+6.2f} "
              f"qmax {z['qmax'][i]:6.1f} h{u} {h[i]:5.1f}")
        n += 1
print("rows:", n)
