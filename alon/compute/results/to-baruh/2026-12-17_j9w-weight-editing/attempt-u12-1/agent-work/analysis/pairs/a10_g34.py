"""Gap-3-4 Goombas (x 740-900): per-decision dump for chosen games, with detected ground Goombas (centre distance) and
step-2 Q (exact, cached) and recorded action.
Usage: python work/analysis/pairs/a10_g34.py CALL EP [EP ...] [--x XLO XHI]"""
import sys
import numpy as np
from pairlib import load, short, a_pref
from goomba import goombas

args = sys.argv[1:]
xlo, xhi = 740, 905
if "--x" in args:
    k = args.index("--x")
    xlo, xhi = int(args[k + 1]), int(args[k + 2])
    args = args[:k]
call = int(args[0])
eps = [int(a) for a in args[1:]]
res, tr, z = load(call)
from pairlib import HERE  # noqa: E402
c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
pos = {r: k for k, r in enumerate(c["rows"])}
for e in eps:
    print(f"=== call {call} ep {e}: {res['episodes'][e]}")
    m = np.flatnonzero((tr["episode"] == e) & (tr["x_before"] >= xlo) & (tr["x_before"] <= xhi))
    for i in m:
        xb = int(tr["x_before"][i])
        gs = goombas(tr["picture"][i], int(z["camera_x"][i]), z["mario_col_pred"][i])
        gtxt = " ".join(f"{cx - xb - 8:+5.0f}" for cx, nb, nd in gs)
        st = 'G' if z['on_ground'][i] else ('^' if z['ascending'][i] else ('v' if z['descending'][i] else '-'))
        if i in pos:
            q = c["q"][pos[i]]
            g = int(np.argmax(q))
            qs = f"s2 {short(g):3s} aP{a_pref(q):+6.2f} RAB{q[4] - q[g]:+6.2f}"
        else:
            qs = "s2 n/a"
        print(f"s{tr['step'][i]:4d} x{xb:5d} dx{z['dx'][i]:+5.1f} ft{z['mario_row_bottom'][i]:3d}{st}"
              f"{'J' if z['can_jump'][i] else ' '} Ap{int(z['a_held_prev'][i]):+d} {short(tr['action'][i]):3s}"
              f"{'*' if tr['random'][i] else ' '} {qs} q{tr['q'][i].max():6.1f} | G: {gtxt}")
