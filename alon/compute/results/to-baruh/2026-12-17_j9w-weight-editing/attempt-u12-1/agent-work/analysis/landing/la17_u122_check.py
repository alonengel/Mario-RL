"""Every recorded row (calls 0-4) with pre122 above T that is NOT an A-held ground state where try3 holds A: state, x,
try3 greedy, A held before, RB_need, and what a capped R+B push of P/2 * clip(pre122 - T, 0, 2) would do to it.
Usage: python work/analysis/landing/la17_u122_check.py [T] [P]"""
import sys

import numpy as np

from lalib import HERE, CALLS, load, HA, ZNAMES, SH

T = float(sys.argv[1]) if len(sys.argv) > 1 else 18.5
P = float(sys.argv[2]) if len(sys.argv) > 2 else 11.5
S = dict(np.load(HERE / "sets.npz", allow_pickle=True))
SETS = list(S["SETS"])
n_f2, n_oth = 0, 0
for c in CALLS:
    d = load(c)
    p = d["pre3"][:, 122].astype(np.float64)
    q = d["Q3"].astype(np.float64)
    g = q.argmax(1)
    og = d["s_on_ground"].astype(bool)
    ahp = d["s_a_held_prev"]
    kset = S["set"][S["call"] == c]
    push = P / 2 * np.clip(p - T, 0, 2)
    q2 = q.copy()
    q2[:, 3] += push
    g2 = q2.argmax(1)
    for k in np.flatnonzero(p > T):
        f2 = og[k] and ahp[k] == 1 and HA[g[k]]
        if f2:
            n_f2 += 1
            continue
        n_oth += 1
        v = "G" if og[k] else ("^" if d["s_ascending"][k] else ("v" if d["s_descending"][k] else "-"))
        print(f"c{c} e{d['episode'][k]} s{d['step'][k]} x{d['x_before'][k]} {ZNAMES[d['zone'][k]]} {v} ft{d['s_mario_row_bottom'][k]} "
              f"set {SETS[kset[k]]} Aprev {ahp[k]} pre122 {p[k]:.2f} push {push[k]:.2f} try3 {SH[g[k]]} RB_need "
              f"{q[k].max() - q[k, 3]:.2f} -> {SH[g2[k]]}{' CHANGED' if g2[k] != g[k] else ''}{' (random row)' if d['random'][k] else ''}")
print(f"rows above {T}: F2 holds {n_f2}, other {n_oth}")
