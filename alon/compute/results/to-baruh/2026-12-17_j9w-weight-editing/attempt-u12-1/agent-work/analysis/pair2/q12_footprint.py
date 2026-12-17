"""Footprint of a reshaped unit-122 A vote, computed linearly from the try4 cache (exact up to float rounding; the
candidate files are replayed exactly with q_replay.py).
New vote (relative to base) V(p) = s*relu(p + a) - s*relu(p) + 0.6*relu(p - b), b = s*a/0.6, p = pre122; try4's vote is
0.6*relu(p). Extra = V - 0.6*relu(p) (0 for p <= -a and p >= b).
For every non-random row (calls 0-5) where the extra push flips try4's greedy action to A, print zone, state, p, gap.
Also lists the target rows (pair take-off decisions of the late arrivals) with their need and the push they get.
Usage: python work/analysis/pair2/q12_footprint.py A S"""
import sys

import numpy as np

from q00_lib import HERE, load, SH, ZNAMES, vstate, CALLS

a, s = float(sys.argv[1]), float(sys.argv[2])
b = s * a / 0.6
lines = [f"floor: a {a}, s {s}, F = {s * a:.2f}, b = {b:.2f}"]


def extra(p):
    p = np.asarray(p, dtype=np.float64)
    return s * np.maximum(p + a, 0) - s * np.maximum(p, 0) + 0.6 * np.maximum(p - b, 0) - 0.6 * np.maximum(p, 0)


TARGETS = {(5, 11, 402), (5, 12, 295), (5, 17, 163), (4, 17, 163), (4, 3, 227)}
nflip = {}
for call in CALLS:
    d = load(call)
    q = d["Q4"].astype(np.float64)
    g = q.argmax(1)
    p = d["pre4"][:, 122].astype(np.float64)
    e = extra(p)
    qn = q.copy()
    qn[:, 5] += e
    gn = qn.argmax(1)
    ch = (gn != g) & ~d["random"]
    for k in np.flatnonzero(ch):
        zn = ZNAMES[d["zone"][k]]
        nflip[zn] = nflip.get(zn, 0) + 1
        tag = "TARGET" if (call, int(d["episode"][k]), int(d["step"][k])) in TARGETS else ""
        lines.append(f"c{call} e{d['episode'][k]:2d} s{d['step'][k]:3d} x{d['x_before'][k]:5d} {zn:8s} {vstate(d, k)} "
                     f"Ap{d['s_a_held_prev'][k]:2d} p122 {p[k]:5.2f} extra {e[k]:4.2f} gap {q[k, g[k]] - q[k, 5]:4.2f} "
                     f"{SH[g[k]]}->{SH[gn[k]]} {tag}")
    for (c_, e_, s_) in TARGETS:
        if c_ != call:
            continue
        k = np.flatnonzero((d["episode"] == e_) & (d["step"] == s_))[0]
        lines.append(f"   target c{c_} e{e_} s{s_}: p122 {p[k]:.2f}, gap to A {q[k, g[k]] - q[k, 5]:.2f}, extra {e[k]:.2f} "
                     f"-> {'flips' if ch[k] else 'NO flip'}")
lines.append("flips by zone: " + ", ".join(f"{k} {v}" for k, v in sorted(nflip.items())))
out = HERE / f"out_q12_footprint_a{a:g}_s{s:g}.txt"
out.write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
