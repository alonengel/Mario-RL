"""The step-2 first-Goomba release rows (unit 10 = relu(pre139 - 12) active): Q margins and pre122 there, to size how a
122-based jump vote would interact with the L139a release.
Usage: python work/analysis/pairs/a20_l139a_rows.py"""
import numpy as np
from pairlib import load, short, HERE, A_ACT

for call in range(4):
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    rows, q, h, pre = c["rows"], c["q"], c["h"], c["pre"]
    for p in np.flatnonzero(h[:, 10] > 0):
        i = rows[p]
        g = int(q[p].argmax())
        print(f"call {call} ep {tr['episode'][i]:2d} s{tr['step'][i]:3d} x {tr['x_before'][i]:4d} ft {z['mario_row_bottom'][i]} "
              f"Ah{int(z['a_held_prev'][i]):+d} rnd {int(tr['random'][i])} h10 {h[p, 10]:.2f} greedy {short(g)} "
              f"Q[g]-Q[RAB] {q[p, g] - q[p, 4]:.2f} Q[g]-maxA {q[p, g] - q[p, A_ACT].max():.2f} pre122 {pre[p, 122]:.2f} "
              f"pre139 {pre[p, 139]:.2f}")
