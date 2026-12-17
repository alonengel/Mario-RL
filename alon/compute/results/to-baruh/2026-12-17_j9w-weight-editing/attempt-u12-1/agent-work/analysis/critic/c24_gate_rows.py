"""List the camscan rows where the gate unit 14 of a candidate decides the greedy action (k = -3..+3), with state,
pre139 / pre367 and the greedy with / without the gate, to see whether the gate only cancels unit-10 misfires or also
vetoes the network's own R+B somewhere.
Usage: python work/analysis/critic/c24_gate_rows.py CAND.npz"""
import sys

import numpy as np

from crlib import HERE, load, load_weights, SH, ZNAMES

w = load_weights(sys.argv[1])
W9 = w["9.weight"].astype(np.float64)
b9 = w["9.bias"].astype(np.float64)
b139 = float(load_weights(HERE.parents[2] / "work" / "try2.npz")["7.bias"][139])
dT10 = float(w["7.bias"][10]) - b139  # unit 10 = pre139 + dT10
S = {k: dict(np.load(HERE / f"camscan_{k:+d}.npz")) for k in (-3, -2, -1, 0, 1, 2, 3)}
call, idx = S[0]["call"], S[0]["idx"]
D = {c: load(c) for c in (0, 1, 2, 3)}
for k in (-3, -2, -1, 0, 1, 2, 3):
    p = S[k]["pre"].astype(np.float64)
    p[:, 10] = p[:, 139] + dT10
    p[:, 14] = p[:, 367] - 8.0
    h = np.maximum(p, 0)
    q = h @ W9.T + b9
    q0 = q - h[:, [14]] * W9[:, 14][None, :]
    q00 = q0 - h[:, [10]] * W9[:, 10][None, :]
    dec = np.flatnonzero(q.argmax(1) != q0.argmax(1))
    n_mis = 0
    for i in dec:
        c, j = int(call[i]), int(idx[i])
        d = D[c]
        mis = q0[i].argmax() != q00[i].argmax()  # without the gate, unit 10 decides this row
        n_mis += mis
        if not mis:
            st = "gnd" if d["on_ground"][j] else ("asc" if d["ascending"][j] else ("desc" if d["descending"][j] else "air"))
            print(f"k{k:+d} c{c} ep{d['episode'][j]:2d} s{d['step'][j]:3d} x{d['x_before'][j]:4d} {ZNAMES[d['zone'][j]]:7s} "
                  f"{st:4s} feet{d['mario_row_bottom'][j]:3d} pre367 {p[i, 367]:6.2f} pre139 {p[i, 139]:6.2f} "
                  f"{SH[q0[i].argmax()]}->{SH[q[i].argmax()]} (own R+B vetoed)")
    print(f"k{k:+d}: gate decides {len(dec)} rows, of which {n_mis} cancel a unit-10 misfire")
