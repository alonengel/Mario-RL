"""Per-decision dump of one game over an x range (all trace rows, valid or not): step, x, dx, Mario's screen x, camera,
scroll, feet row, vertical state, blocked flag, A held before, recorded action (* random), try4 greedy (valid rows).
Usage: python work/analysis/pair2/q18_dump.py CALL EP XLO XHI"""
import sys

import numpy as np

from q00_lib import HERE, ROOT, load_call, SH

call, ep, xlo, xhi = (int(v) for v in sys.argv[1:5])
res, tr = load_call(call)
z = dict(np.load(ROOT / "work" / "analysis" / "state" / f"state_{call:03d}.npz"))
c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
pos = {int(r): k for k, r in enumerate(c["rows"])}
idx = np.flatnonzero((tr["episode"] == ep) & (tr["x_before"] >= xlo) & (tr["x_before"] <= xhi))
print(f"c{call} e{ep} max x {res['episodes'][ep]['max_x']}")
for i in idx:
    st = "G" if z["on_ground"][i] else ("^" if z["ascending"][i] else ("v" if z["descending"][i] else
                                                                       ("-" if z["airborne"][i] else "?")))
    k = pos.get(int(i))
    g4 = SH[int(c["Q4"][k].argmax())] if k is not None else "?"
    print(f"s{tr['step'][i]:3d} x{tr['x_before'][i]:5d} dx{z['dx'][i]:4.0f} msx{z['mario_screen_x'][i]:4d} cam{z['camera_x'][i]:5d} "
          f"scr{z['scroll'][i]:3d} ft{z['mario_row_bottom'][i]:3d} {st} {'B' if z['blocked'][i] else ' '} "
          f"Ap{z['a_held_prev'][i]:2d} {SH[tr['action'][i]]:>3s}{'*' if tr['random'][i] else ' '} g4 {g4}")
