"""Cross-check of the Goomba positions at the x-1800 pair (and the x-1984 pair) with the ground-Goomba detector of the
pairs area (pairs/goomba.py: bright body in rows 69-72 + dark feet in rows 71-73, Mario's columns masked), against
the residual blobs of f05. Prints per decision (x >= XLO): Mario x, camera, goomba.py centres, f05 ground blobs.
Usage: python work/analysis/far/f14_pair1800.py [XLO]
"""
import sys
import numpy as np
from farlib import load, ROOT, short, tag
from f05_objects import objects_in

sys.path.insert(0, str(ROOT / "work" / "analysis" / "pairs"))
from goomba import goombas  # noqa: E402

XLO = int(sys.argv[1]) if len(sys.argv) > 1 else 1700
for call in (0, 2, 4):
    res, tr, z = load(call)
    for r in res["episodes"]:
        if r["max_x"] <= 1700:
            continue
        e = r["episode"]
        m = np.flatnonzero((tr["episode"] == e) & (tr["x_before"] >= XLO))
        print(f"=== call {call} game {e} (max x {r['max_x']}) ===")
        for i in m:
            cam = int(z["camera_x"][i])
            col = z["mario_col"][i] if np.isfinite(z["mario_col"][i]) else z["mario_col_pred"][i]
            gs = goombas(tr["picture"][i], cam, col)
            ob = objects_in(tr["picture"][i], cam, z, i, 18)
            blobs = [0.5 * (a + b) for a, b, r0, r1, n, sg in ob if r0 >= 67 and r1 >= 70 and n >= 6 and a > 1740]
            xb = int(tr["x_before"][i])
            print(f" s{tr['step'][i]:4d} x{xb:5d} cam {cam:5d} {short(tr['action'][i]):>3s}{'*' if tr['random'][i] else ' '} "
                  f"ft{z['mario_row_bottom'][i]:3d} {tag(z, i)} goomba.py: "
                  + " ".join(f"{g[0]:.0f}({g[0] - xb - 8:+.0f})" for g in gs if g[0] > 1700)
                  + " | f05: " + " ".join(f"{b:.0f}({b - xb - 8:+.0f})" for b in blobs))
