"""Compact table of every post-pit-2 arrival (calls 0-3): the pit-2 landing (x, A held), and every decision at x 1474-1522
with ground/air, detected first-Goomba centre distance dc1, recorded action, step-2 greedy, a_pref (step 2), and the step-2
Q gaps of R+A+B, R+A and A below the greedy action; plus pre122. Outcome = result.json.
Usage: python work/analysis/pairs/a25_arrival_table.py"""
import numpy as np
from pairlib import load, short, a_pref, HERE
from pairrows import ARR

dcz = dict(np.load(HERE / "dc_all.npz", allow_pickle=True))
off = 0
for call in range(4):
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    rows, q, pre = c["rows"], c["q"], c["pre"]
    dc1 = dcz["dc1"][off:off + len(rows)]
    off += len(rows)
    x = tr["x_before"][rows]
    ep = tr["episode"][rows]
    ft = z["mario_row_bottom"][rows]
    gnd = z["on_ground"][rows].astype(bool) | ((ft >= 70) & (ft <= 74) & ~z["ascending"][rows].astype(bool))
    for e in ARR[call]:
        r = res["episodes"][e]
        m = np.flatnonzero((ep == e) & (x >= 1424) & (x <= 1460) & gnd)
        land = f"first ground row at x {x[m[0]]} (A held prev {int(z['a_held_prev'][rows[m[0]]])})" if len(m) else "no ground row 1424-1460"
        print(f"c{call} e{e:2d} max {r['max_x']} {r['end']}; {land}")
        for p in np.flatnonzero((ep == e) & (x >= 1474) & (x <= 1522)):
            i = rows[p]
            g = int(q[p].argmax())
            print(f"    s{tr['step'][i]:3d} x {x[p]:4d} {'G' if gnd[p] else 'a'} Ah{int(z['a_held_prev'][i]):+d} d1 {dc1[p]:4.0f} "
                  f"rec {short(tr['action'][i]):3s}{'*' if tr['random'][i] else ' '} s2 {short(g):3s} aP {a_pref(q[p]):+6.2f} "
                  f"gapRAB {q[p, g] - q[p, 4]:5.2f} gapRA {q[p, g] - q[p, 2]:5.2f} gapA {q[p, g] - q[p, 5]:5.2f} pre122 {pre[p, 122]:6.2f}")
