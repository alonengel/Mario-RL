"""The x-1800 Goomba pair in call 4 (games 3, 10, 18) and the Koopa (games 4, 24): per decision from x 1600 to the
end, with the ground-enemy detector of work/analysis/pairs/goomba.py (dc = centre distance from x + 8), h1 (T2 unit,
relu(pre189 - 20)), the try3 greedy action and the greedy action without T2.
Usage: python work/analysis/critic2/k20_x1800.py"""
import sys

import numpy as np

from k00_lib import load, nets, SH, ROOT, state_str, apref

sys.path.insert(0, str(ROOT / "work" / "analysis" / "pairs"))
from goomba import goombas  # noqa: E402

W3 = nets(["try3"])["try3"]["9.weight"].astype(np.float64)
d = load(4)
tr = d["tr"]
z = dict(np.load(ROOT / "work" / "analysis" / "state" / "state_004.npz"))
h = np.maximum(d["pre3"].astype(np.float64), 0)
q = d["Q_try3"].astype(np.float64)
g = q.argmax(1)
g_noT2 = (q - h[:, [1]] * W3[:, 1][None, :]).argmax(1)
ap = apref(q)
for ep in (3, 10, 18, 4, 24):
    m = np.flatnonzero((d["episode"] == ep) & (d["x_before"] >= 1600))
    print(f"\n=== e{ep}: max x {d['ep_max'][m[0]]}")
    for i in m:
        r = d["rows"][i]
        gs = goombas(tr["picture"][r], int(z["camera_x"][r]), z["mario_col_pred"][r])
        dcs = [cx - d["x_before"][i] - 8 for cx, nb, nd in gs if cx - d["x_before"][i] - 8 > -24]
        print(f"s{d['step'][i]:3d} x{d['x_before'][i]:5d} ft{d['mario_row_bottom'][i]:3d} {state_str(d, i):4s} "
              f"Ap{d['a_held_prev'][i]:2d} rec {SH[d['action'][i]]:>3s}{'*' if d['random'][i] else ' '} try3 {SH[g[i]]:>3s} "
              f"noT2 {SH[g_noT2[i]]:>3s} aP {ap[i]:+6.2f} h1 {h[i,1]:4.1f} pre189 {d['pre3'][i,189]:5.1f} "
              f"dc {' '.join(f'{v:+.0f}' for v in dcs)}")
