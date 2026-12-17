"""Camscan rows (k = -3..+3) outside the first-Goomba zone where unit 10 of a candidate decides the greedy action
(with the candidate's gate unit 14 active, if any).
Usage: python work/analysis/critic/c25_u10_outside.py CAND.npz"""
import sys

import numpy as np

from crlib import HERE, ROOT, load, load_weights, SH, ZNAMES

w = load_weights(sys.argv[1])
t2 = load_weights(ROOT / "work" / "try2.npz")
W9 = w["9.weight"].astype(np.float64)
b9 = w["9.bias"].astype(np.float64)
dT10 = float(w["7.bias"][10] - t2["7.bias"][139])
gate = bool((w["9.weight"][:, 14] != 0).any()) and np.array_equal(w["7.weight"][14], t2["7.weight"][367])
dT14 = float(w["7.bias"][14] - t2["7.bias"][367]) if gate else None
S = {k: dict(np.load(HERE / f"camscan_{k:+d}.npz")) for k in (-3, -2, -1, 1, 2, 3)}
call, idx = S[1]["call"], S[1]["idx"]
D = {c: load(c) for c in (0, 1, 2, 3)}
for k, s in S.items():
    p = s["pre"].astype(np.float64)
    p[:, 10] = p[:, 139] + dT10
    if gate:
        p[:, 14] = p[:, 367] + dT14
    h = np.maximum(p, 0)
    q = h @ W9.T + b9
    q0 = q - h[:, [10]] * W9[:, 10][None, :]
    for i in np.flatnonzero(q.argmax(1) != q0.argmax(1)):
        c, j = int(call[i]), int(idx[i])
        d = D[c]
        if 200 <= d["x_before"][j] < 330:
            continue
        st = "gnd" if d["on_ground"][j] else ("asc" if d["ascending"][j] else ("desc" if d["descending"][j] else "air"))
        print(f"k{k:+d} c{c} ep{d['episode'][j]:2d} s{d['step'][j]:3d} x{d['x_before'][j]:4d} {ZNAMES[d['zone'][j]]:7s} "
              f"{st:4s} feet{d['mario_row_bottom'][j]:3d} sx{d['mario_screen_x'][j] + 3 * k:4d} pre139 {p[i, 139]:6.2f} "
              f"pre367 {p[i, 367]:6.2f} {SH[q0[i].argmax()]}->{SH[q[i].argmax()]}")
