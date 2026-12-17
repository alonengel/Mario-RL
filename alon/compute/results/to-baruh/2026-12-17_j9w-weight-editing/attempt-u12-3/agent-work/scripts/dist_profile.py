"""Activation of selected units vs distance of Mario from the blocking face of pipes 3/4 (and 2), non-HIGH rows,
calls 000 and 001 (recorded hidden). Also by jump phase for call 000. python dist_profile.py"""
import numpy as np

from common import ROOT, load_trace

UNITS = [463, 367, 349, 322, 432, 379, 335, 137, 244]
FACES = {"p2": 594, "p3": 722, "p4": 898}
bins = [(-1, 1), (1, 4), (4, 10), (10, 20), (20, 35), (35, 60), (60, 90), (90, 130)]
for call in (0, 1):
    t, _ = load_trace(call)
    h = t["hidden"].astype(np.float32)
    x, qmax = t["x_before"], t["q"].max(1)
    print(f"=== call {call}: mean activation by distance (face x - Mario x), rows with Qmax <= 30 and the pipe at screen centre")
    for pname, face in FACES.items():
        d = face - x
        # 'pipe at screen centre' proxy: unit 349 or 322 on (the blocked-by-pipe scene)
        scene = (h[:, 349] > 3) | (h[:, 322] > 3)
        print(f"  {pname} (face {face})   n    " + " ".join(f"u{u:>4d}" for u in UNITS))
        for lo, hi in bins:
            m = (d > lo) & (d <= hi) & (qmax <= 30) & scene
            if m.sum() >= 3:
                print(f"    d ({lo:3d},{hi:3d}] {m.sum():5d}  " + " ".join(f"{h[m, u].mean():5.1f}" for u in UNITS))
