"""Where do the step 1-4 edits act and decide beyond the post-pit-2 pair? For every valid row with x >= XLO (default 1424)
of calls 0-5: each edit's contribution to Q (copy units 0 1 2 4 5 6 7 10 12: h_u * W9[:, u]; E1 = h367 * dW9[:, 367];
P1 = h122 * dW9[:, 122], dW9 = try4 - base) and whether removing it changes the try4 greedy action ('decides').
Usage: python work/analysis/koopa/ko14_edits_far.py [XLO] > work/analysis/koopa/out_ko14_edits_far.txt
"""
import sys
import numpy as np
from kolib import load, cache, short, step4, ROOT, load_weights, zone_of

XLO = int(sys.argv[1]) if len(sys.argv) > 1 else 1424
w4 = step4()
b0 = load_weights(ROOT / "base.npz")
W9 = w4["9.weight"].astype(np.float64)
dW9 = W9 - b0["9.weight"].astype(np.float64)
EDITS = {f"u{u}": ("copy", u) for u in (0, 1, 2, 4, 5, 6, 7, 10, 12)}
EDITS["E1(367)"] = ("delta", 367)
EDITS["P1(122)"] = ("delta", 122)
tot = {}
for call in range(6):
    res, tr, z = load(call)
    c = cache(call)
    rows = c["rows"]
    sel = np.flatnonzero(tr["x_before"][rows] >= XLO)
    h = np.maximum(c["pre"][sel].astype(np.float64), 0)
    q = c["q4"][sel].astype(np.float64)
    g = q.argmax(1)
    for name, (kind, u) in EDITS.items():
        col = W9[:, u] if kind == "copy" else dW9[:, u]
        contrib = h[:, u:u + 1] * col[None, :]
        act = h[:, u] > 0
        if not act.any():
            continue
        g0 = (q - contrib).argmax(1)
        dec = act & (g0 != g)
        tot.setdefault(name, [0, 0])
        tot[name][0] += int(act.sum())
        tot[name][1] += int(dec.sum())
        for p in np.flatnonzero(dec):
            i = rows[sel[p]]
            print(f"c{call} e{tr['episode'][i]:2d} s{tr['step'][i]:4d} x{tr['x_before'][i]:5d} {zone_of(tr['x_before'][i]):6s} "
                  f"ft{z['mario_row_bottom'][i]:3d} Ah{z['a_held_prev'][i]:+d} rec {short(tr['action'][i]):>3s}"
                  f"{'*' if tr['random'][i] else ' '} {name:8s} h {h[p, u]:5.1f}: {short(g0[p])} -> {short(g[p])}")
print(f"\nx >= {XLO}, calls 0-5 (try4 on all recorded observations): edit: active rows, deciding rows")
for k, (a, d) in tot.items():
    print(f"  {k:8s} active {a:4d} decides {d:3d}")
