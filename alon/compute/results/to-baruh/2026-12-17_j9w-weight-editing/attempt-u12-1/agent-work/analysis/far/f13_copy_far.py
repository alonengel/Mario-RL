"""Which edited units act in the far level (x >= 1424), calls 0-4, step-3 network (exact, cache3)?
For each copy unit (0 C1, 1 T2, 2 T3, 4 step-3 L-veto, 7 T1, 10 T4) and for step 3's unit-122 A vote (+0.6 per unit) and
E1 (unit 367's R+A +0.2): rows where it is active, and rows where it DECIDES the step-3 greedy (removing its push
changes the argmax). Non-random rows only for 'decides'.
Usage: python work/analysis/far/f13_copy_far.py > work/analysis/far/out_f13_copy_far.txt
"""
import numpy as np
from farlib import load, HERE, step, short, tag

w3 = step(3)
W9, b9 = w3["9.weight"].astype(np.float64), w3["9.bias"].astype(np.float64)
for call in range(5):
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache3_{call:03d}.npz"))
    rows = c["rows"]
    pre = c["pre"].astype(np.float64)
    h = np.maximum(pre, 0)
    q = h @ W9.T + b9
    g = q.argmax(1)
    x = tr["x_before"][rows]
    far = x >= 1424
    rnd = tr["random"][rows]
    print(f"=== call {call}: far rows {far.sum()}")
    pushes = {f"u{u}": (lambda u=u: h[:, u:u + 1] * W9[:, u][None, :]) for u in (0, 1, 2, 4, 7, 10)}
    pushes["122vote"] = lambda: np.outer(h[:, 122], np.eye(12)[5] * 0.6)
    pushes["E1(367)"] = lambda: np.outer(h[:, 367], np.eye(12)[2] * 0.2)
    for name, fn in pushes.items():
        P = fn()
        act = far & (np.abs(P).sum(1) > 0)
        if not act.any():
            continue
        dec = act & ((q - P).argmax(1) != g) & ~rnd
        line = f"  {name:8s} active {act.sum():3d} far rows (x {x[act].min()}-{x[act].max()}); decides {dec.sum()}"
        print(line)
        for k in np.flatnonzero(dec):
            i = rows[k]
            print(f"      e{tr['episode'][i]:2d} s{tr['step'][i]:4d} x{x[k]:5d} ft{z['mario_row_bottom'][i]:3d} {tag(z, i)} "
                  f"Ah{z['a_held_prev'][i]:+d}: without -> {short((q[k] - P[k]).argmax())}, with -> {short(g[k])} "
                  f"(recorded {short(tr['action'][i])}{'*' if tr['random'][i] else ''})")
    big = far & (pre[:, 139] > 8)
    for k in np.flatnonzero(big):
        i = rows[k]
        print(f"  pre139 > 8: e{tr['episode'][i]} s{tr['step'][i]} x{x[k]} pre139 {pre[k, 139]:.1f} (unit 10 = "
              f"{h[k, 10]:.1f})")
