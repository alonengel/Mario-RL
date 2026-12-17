"""Unit 10 (relu(pre139 - 12) -> R+B, 9.weight[3,10] = 10 in step 3): every row where it is active in calls 0-4, with
the Q values of the top actions under try3, under try3 without unit 10's whole column, and under try2's size (2.0).
Also: the largest pre139 outside the first-Goomba zone per call (how close to firing), and the margins at the rows
where unit 10 decides.
Usage: python work/analysis/critic2/k08_u10.py"""
import numpy as np

from k00_lib import load, SH, HA, ZNAMES, state_str

for call in range(5):
    d = load(call)
    pre = d["pre3"].astype(np.float64)
    h = np.maximum(pre, 0)
    q3 = d["Q_try3"].astype(np.float64)
    g3 = q3.argmax(1)
    q0 = q3.copy()
    q0[:, 3] -= 10.0 * h[:, 10]
    q2s = q3.copy()
    q2s[:, 3] -= 8.0 * h[:, 10]
    g0, g2s = q0.argmax(1), q2s.argmax(1)
    act = np.flatnonzero(h[:, 10] > 0)
    print(f"\n===== call {call}: unit 10 active on {len(act)} rows")
    for i in act:
        o = np.argsort(-q3[i])
        print(f"  e{d['episode'][i]:2d} s{d['step'][i]:3d} x{d['x_before'][i]:5d} {ZNAMES[d['zone'][i]]:7s} "
              f"{state_str(d, i):4s} Ap{d['a_held_prev'][i]:2d} h10 {h[i,10]:.2f} (pre139 {pre[i,139]:.2f}) "
              f"rec {SH[d['action'][i]]}{'*' if d['random'][i] else ''} | try3 {SH[g3[i]]} "
              f"[{', '.join(f'{SH[a]} {q3[i,a]:.1f}' for a in o[:3])}] | without unit 10 {SH[g0[i]]} "
              f"(RB {q0[i,3]:.1f}, best {q0[i].max():.1f}) | with step-2 size 2.0 {SH[g2s[i]]}")
    g1 = (d["x_before"] >= 200) & (d["x_before"] < 340)
    out = ~g1
    k = np.argsort(-pre[out, 139])[:3]
    idx = np.flatnonzero(out)[k]
    print("  largest pre139 outside x 200-340: " + "; ".join(
        f"e{d['episode'][i]} s{d['step'][i]} x{d['x_before'][i]} {pre[i,139]:.2f}" for i in idx))
