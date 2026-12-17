"""Cross-area check: where did step 4's capped ramp (units 5/6 on pre122, R+B +5.75*(relu(pre122-18.5)-relu(pre122-20.5)))
fire outside the first Goomba, in calls 0-5 (try4 on all recorded observations)? For every row with h5 > 0 and x > 330:
Q of try4, Q without units 5/6, Q without units 5/6 and 10, greedy actions, a_pref, state, Goomba distances.
Also: the largest pre122 per zone (all calls) against the ramp thresholds.
Usage: python work/analysis/koopa/ko16_g1r_pair.py > work/analysis/koopa/out_ko16_g1r_pair.txt
"""
import numpy as np
from kolib import load, cache, short, tag, a_pref, goombas, step4, zone_of, ZONES

W9 = step4()["9.weight"].astype(np.float64)
mx = {}
for call in range(6):
    res, tr, z = load(call)
    c = cache(call)
    rows = c["rows"]
    pre = c["pre"].astype(np.float64)
    h = np.maximum(pre, 0)
    q = c["q4"].astype(np.float64)
    x = tr["x_before"][rows]
    for n, a, b in ZONES:
        m = (x >= a) & (x < b)
        if m.any():
            mx[n] = max(mx.get(n, -99), float(pre[m, 122].max()))
    for p in np.flatnonzero((h[:, 5] > 0) & (x > 330)):
        i = rows[p]
        q0 = q[p] - h[p, 5] * W9[:, 5] - h[p, 6] * W9[:, 6]
        q00 = q0 - h[p, 10] * W9[:, 10]
        cam = int(z["camera_x"][i])
        col = z["mario_col"][i] if np.isfinite(z["mario_col"][i]) else z["mario_col_pred"][i]
        gs = [g[0] - x[p] - 8 for g in goombas(tr["picture"][i], cam, col)]
        print(f"c{call} e{tr['episode'][i]:2d} s{tr['step'][i]:4d} x{x[p]:5d} {zone_of(x[p]):6s} ft{z['mario_row_bottom'][i]:3d} "
              f"{tag(z, i)} Ah{z['a_held_prev'][i]:+d} rec {short(tr['action'][i]):>3s}{'*' if tr['random'][i] else ' '} "
              f"pre122 {pre[p, 122]:5.1f} push {h[p, 5] * W9[3, 5] + h[p, 6] * W9[3, 6]:5.2f} h10 {h[p, 10]:.1f} | try4 "
              f"{short(q[p].argmax()):>3s} aP {a_pref(q[p]):+6.2f} | w/o 5,6 {short(q0.argmax()):>3s} aP {a_pref(q0):+6.2f} | "
              f"w/o 5,6,10 {short(q00.argmax()):>3s} aP {a_pref(q00):+6.2f} | G {' '.join(f'{g:+.0f}' for g in gs)} "
              f"(game max x {res['episodes'][tr['episode'][i]]['max_x']})")
print("\nmax pre122 per zone, calls 0-5 (ramp starts at 18.5, full at 20.5):")
print("  " + ", ".join(f"{k} {v:+.1f}" for k, v in mx.items()))
