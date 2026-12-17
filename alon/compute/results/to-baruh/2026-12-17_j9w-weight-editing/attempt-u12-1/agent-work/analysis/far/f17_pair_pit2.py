"""Call 4 at the post-pit-2 pair: Goomba centre distances (pairs/goomba.py detector) at every decision with x 1470-1560,
to check the take-off distance of the step-3 unit-122 A jumps (dc1 = first Goomba centre - (x + 8)).
Usage: python work/analysis/far/f17_pair_pit2.py
"""
import sys
import numpy as np
from farlib import load, ROOT, short, tag

sys.path.insert(0, str(ROOT / "work" / "analysis" / "pairs"))
from goomba import goombas  # noqa: E402

res, tr, z = load(4)
for e in (3, 4, 10, 17, 18, 24):
    m = np.flatnonzero((tr["episode"] == e) & (tr["x_before"] >= 1470) & (tr["x_before"] <= 1560))
    print(f"=== call 4 game {e} (max x {res['episodes'][e]['max_x']}) ===")
    for i in m:
        cam = int(z["camera_x"][i])
        col = z["mario_col"][i] if np.isfinite(z["mario_col"][i]) else z["mario_col_pred"][i]
        gs = [g for g in goombas(tr["picture"][i], cam, col) if g[0] > tr["x_before"][i] - 30]
        xb = int(tr["x_before"][i])
        print(f" s{tr['step'][i]:4d} x{xb:5d} {short(tr['action'][i]):>3s}{'*' if tr['random'][i] else ' '} "
              f"ft{z['mario_row_bottom'][i]:3d} {tag(z, i)} Ah{z['a_held_prev'][i]:+d} goombas: "
              + " ".join(f"{g[0]:.0f}(dc {g[0] - xb - 8:+.0f})" for g in gs))
