"""Dump of one game's decisions (try4 exact cache): step, x, dx, recorded action, try4 greedy, a_pref, gap, feet + tag, A held,
pre122, h5/h6 (step-4 ramp), the R+B push of units 5/6, active copy units, Goomba distances (pairs/goomba.py, x > 1380)
and the Koopa distance (far rows).
Usage: python work/analysis/koopa/ko15_dump.py CALL EP FROM TO
"""
import sys
import numpy as np
from kolib import load, cache, short, tag, a_pref, goombas, step4

call, e, lo, hi = map(int, sys.argv[1:5])
res, tr, z = load(call)
c = cache(call)
W9 = step4()["9.weight"].astype(np.float64)
pos = {r: k for k, r in enumerate(c["rows"])}
for i in np.flatnonzero((tr["episode"] == e) & (tr["step"] >= lo) & (tr["step"] < hi)):
    xb = int(tr["x_before"][i])
    if i not in pos:
        print(f" s{tr['step'][i]:4d} x{xb:5d} (no full observation)")
        continue
    k = pos[i]
    pre = c["pre"][k].astype(np.float64)
    h = np.maximum(pre, 0)
    q = c["q4"][k].astype(np.float64)
    od = np.argsort(-q)
    cam = int(z["camera_x"][i])
    col = z["mario_col"][i] if np.isfinite(z["mario_col"][i]) else z["mario_col_pred"][i]
    gs = [g[0] - xb - 8 for g in goombas(tr["picture"][i], cam, col)]
    push = h[5] * W9[3, 5] + h[6] * W9[3, 6]
    cu = " ".join(f"u{u}={h[u]:.1f}" for u in (0, 1, 2, 4, 7, 10, 12) if h[u] > 0)
    print(f" s{tr['step'][i]:4d} x{xb:5d} dx{z['dx'][i]:+3.0f} {short(tr['action'][i]):>3s}{'*' if tr['random'][i] else ' '}"
          f" G4 {short(od[0]):>3s} aP {a_pref(q):+6.2f} gap {q[od[0]] - q[od[1]]:5.2f}({short(od[1]):>3s})"
          f" ft{z['mario_row_bottom'][i]:3d} {tag(z, i)} Ah{z['a_held_prev'][i]:+d} p122 {pre[122]:+6.1f}"
          f" RBpush56 {push:5.2f} G[{' '.join(f'{g:+.0f}' for g in gs)}] {cu}")
