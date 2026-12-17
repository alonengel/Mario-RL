"""Gate variants for unit 10's pipe-zone misfire: an R+B veto carried by g = relu(pre367 - Tg) (a thresholded copy of the
'blocked by a tall pipe' unit 367 in a dead unit), for Tg = 6 (same as unit 7), 8, 9, 10.
For the 65 camscan rows where unit 10 decides at x 840-950 (k = +1..+3): pre367 there, and the veto per unit of g
needed to cancel unit 10 (max / q90). For the recorded rows of calls 0-3 (unshifted): the decisions that a veto of
the needed size (max need x 1.2, rounded up to 0.25) changes.
With an argument T10 the unit-10 threshold is T10 instead of 12 (unit 10 = relu(pre139 - T10)).
Usage: python work/analysis/critic/c19_gate_unit.py [T10]"""
import sys

import numpy as np

from crlib import HERE, load, nets, ZNAMES, SH, HA

T10 = float(sys.argv[1]) if len(sys.argv) > 1 else 12.0
print(f"unit-10 threshold {T10}")
w = nets()["try2"]
W9 = w["9.weight"].astype(np.float64)
b9 = w["9.bias"].astype(np.float64)
S = {k: dict(np.load(HERE / f"camscan_{k:+d}.npz")) for k in (-3, -2, -1, 0, 1, 2, 3)}
for k in S:
    S[k]["pre"] = S[k]["pre"].astype(np.float64)
    S[k]["pre"][:, 10] = S[k]["pre"][:, 139] - T10
call, idx = S[0]["call"], S[0]["idx"]
D = {c: load(c) for c in (0, 1, 2, 3)}
x = np.concatenate([D[c]["x_before"][idx[call == c]] for c in (0, 1, 2, 3)])
zone = np.concatenate([D[c]["zone"][idx[call == c]] for c in (0, 1, 2, 3)])
rnd = np.concatenate([D[c]["random"][idx[call == c]] for c in (0, 1, 2, 3)])
mis = []  # (k, row, excess, pre367)
for k in (-3, -2, -1, 1, 2, 3):
    p = S[k]["pre"].astype(np.float64)
    h = np.maximum(p, 0)
    q = h @ W9.T + b9
    q0 = q - h[:, [10]] * W9[:, 10][None, :]
    dec = (q.argmax(1) != q0.argmax(1)) & (x >= 840) & (x < 950)
    for i in np.flatnonzero(dec):
        oth = q[i].copy()
        oth[3] = -np.inf
        mis.append((k, i, q[i, 3] - oth.max(), p[i, 367]))
pre367 = np.array([m[3] for m in mis])
exc = np.array([m[2] for m in mis])
print(f"misfire rows {len(mis)}: pre367 min {pre367.min():.2f} q10 {np.quantile(pre367, .1):.2f} median "
      f"{np.median(pre367):.2f}")
p0 = S[0]["pre"].astype(np.float64)
h0 = np.maximum(p0, 0)
q_base = h0 @ W9.T + b9
g_base = q_base.argmax(1)
for Tg in (6.0, 8.0, 9.0, 10.0):
    g = np.maximum(pre367 - Tg, 0)
    ok = g > 0
    need = exc[ok] / g[ok]
    V = np.ceil(need.max() * 1.2 * 4) / 4 if ok.any() else 0
    print(f"\nTg {Tg}: rows gateable {ok.sum()}/{len(mis)}; need per unit max {need.max():.2f} q90 "
          f"{np.quantile(need, .9):.2f}; chosen veto V = {V}")
    gate = np.maximum(p0[:, 367] - Tg, 0)
    q = q_base.copy()
    q[:, 3] -= V * gate
    gg = q.argmax(1)
    ch = (gg != g_base) & ~rnd
    print(f"   recorded non-random decisions changed: {ch.sum()} (by call {np.bincount(call[ch], minlength=4).tolist()})")
    for i in np.flatnonzero(ch):
        c, j = int(call[i]), int(idx[i])
        d = D[c]
        st = "gnd" if d["on_ground"][j] else ("asc" if d["ascending"][j] else ("desc" if d["descending"][j] else "air"))
        print(f"   c{c} ep{d['episode'][j]} s{d['step'][j]} x{d['x_before'][j]} {ZNAMES[zone[i]]} {st} pre367 "
              f"{p0[i, 367]:.2f} {SH[g_base[i]]}->{SH[gg[i]]}")
    # residual misfires (rows where unit 10 still decides after the gate)
    still = 0
    for (k, i, e, p367) in mis:
        p = S[k]["pre"][i].astype(np.float64)
        h = np.maximum(p, 0)
        qq = h @ W9.T + b9
        qq[3] -= V * max(p[367] - Tg, 0)
        q0 = qq - h[10] * W9[:, 10]
        still += qq.argmax() != q0.argmax()
    print(f"   camscan misfire rows where unit 10 still decides after the gate: {still}")
