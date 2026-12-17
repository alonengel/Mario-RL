"""Every arrival at the post-pit-2 Goomba pair in calls 0-3: per decision from the pit-2 landing (x >= XLO) to the death
or until Mario is past the pair: x, dx, feet row, ground/air, A held in the previous decision, action (* random),
recorded greedy + a_pref + gap, Q[R+A+B]-Q[greedy], Q[R+A]-Q[greedy], and the detected ground Goombas as centre distance
dc = Goomba centre - (Mario x + 8) (Mario x = x_before = left edge).
Usage: python work/analysis/pairs/a04_arrivals.py [XLO XHI]"""
import sys
import numpy as np
from pairlib import load, short
from goomba import goombas

XLO = int(sys.argv[1]) if len(sys.argv) > 1 else 1424
XHI = int(sys.argv[2]) if len(sys.argv) > 2 else 1600
ARR = {0: [2], 1: [5], 2: [6, 10, 11, 21, 24, 26], 3: [0, 2, 6, 13, 15, 23]}
for call, eps in ARR.items():
    res, tr, z = load(call)
    for e in eps:
        print(f"=== call {call} ep {e}: max x {res['episodes'][e]['max_x']} end {res['episodes'][e]['end']}")
        m = np.flatnonzero((tr["episode"] == e) & (tr["x_before"] >= XLO) & (tr["x_before"] <= XHI))
        # restrict to the first contiguous stretch after the pit (and up to 30 decisions)
        m = m[:40]
        for i in m:
            q = tr["q"][i]
            g = int(np.argmax(q))
            od = np.argsort(-q)
            xb = int(tr["x_before"][i])
            cam = int(z["camera_x"][i])
            gs = goombas(tr["picture"][i], cam, z["mario_col_pred"][i])
            gtxt = " ".join(f"{cx - xb - 8:+5.0f}({nb},{nd})" for cx, nb, nd in gs)
            st = 'G' if z['on_ground'][i] else ('^' if z['ascending'][i] else ('v' if z['descending'][i] else '-'))
            print(f"s{tr['step'][i]:4d} x{xb:5d} dx{z['dx'][i]:+5.1f} ft{z['mario_row_bottom'][i]:3d}{st}"
                  f"{'J' if z['can_jump'][i] else ' '} Ap{int(z['a_held_prev'][i]):+d} "
                  f"{short(tr['action'][i]):3s}{'*' if tr['random'][i] else ' '} gr {short(g):3s} aP{z['a_pref'][i]:+6.2f} "
                  f"gap{q[od[0]] - q[od[1]]:5.2f} RAB{q[4] - q[g]:+6.2f} RA{q[2] - q[g]:+6.2f} q{q.max():6.1f} | G: {gtxt}")
