"""Which hidden units carry the Goomba effect at the MID jump (k1, k2 and on the blocks)?
For each decision: hidden (try1) with and without the erased objects (l12_erase_lib), the largest unit changes and
their contribution to RAB-RB and RA-RB (centred W9 differences).
Usage: python work/analysis/late/l14_erase_units.py CALL EP STEP [STEP ...] [-- CALL EP STEP ...]"""
import sys
import numpy as np
from latelib import load, load_weights, qh, obs_for, stack_index, short, ROOT
from l12_erase_lib import erase_frame, box

w1 = load_weights(ROOT / "work" / "try1.npz")
W9 = w1["9.weight"].astype(np.float64)
groups, cur = [], []
for a in sys.argv[1:]:
    if a == "--":
        groups.append(cur)
        cur = []
    else:
        cur.append(int(a))
groups.append(cur)
acc = {}
for g in groups:
    call, e, steps = g[0], g[1], g[2:]
    res, tr, z = load(call)
    si = stack_index(tr)
    for s in steps:
        i = int(np.flatnonzero((tr["episode"] == e) & (tr["step"] == s))[0])
        obs = obs_for(tr, np.array([i]))
        er = obs.copy()
        for j in range(4):
            r = si[i, j]
            er[0, j], _ = erase_frame(obs[0, j], int(z["camera_x"][r]), box(z, r))
        q, h = qh(w1, np.concatenate([obs, er]))
        dh = h[0] - h[1]
        d_rab = dh * (W9[4] - W9[3])
        d_ra = dh * (W9[2] - W9[3])
        print(f"c{call} e{e} s{s} x{tr['x_before'][i]} ft{z['mario_row_bottom'][i]}: dQ(RAB-RB) {d_rab.sum():+.2f} "
              f"dQ(RA-RB) {d_ra.sum():+.2f}")
        top = np.argsort(-np.abs(d_rab) - np.abs(d_ra))[:8]
        print("   " + "  ".join(f"u{u}: {h[1][u]:.1f}->{h[0][u]:.1f} (RAB {d_rab[u]:+.2f}, RA {d_ra[u]:+.2f})" for u in top))
