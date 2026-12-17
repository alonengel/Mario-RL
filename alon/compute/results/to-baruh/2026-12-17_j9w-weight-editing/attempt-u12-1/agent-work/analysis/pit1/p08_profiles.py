"""Per-row profiles of chosen units along the pit-1 approaches (x 930-1110), step-3 network (cache3).

Usage: python p08_profiles.py CALL EP [UNITS...]
Default units: 379 463 367 307 227 305 486 129 230 15
Columns: step, x, feet row, dx_prev, zone, step-3 greedy, step-3 a_pref, recorded action, then the pre-activations.
"""
import sys

import numpy as np

from p1lib import HERE, load, cache, SHORT, apref

call, e = int(sys.argv[1]), int(sys.argv[2])
units = [int(u) for u in sys.argv[3:]] or [379, 463, 367, 307, 227, 305, 486, 129, 230, 15]
res, tr, z = load(call)
c = cache(call)
pos = {r: i for i, r in enumerate(c["rows"])}
zone = np.load(HERE / "zones.npz")[f"zone_{call}"]
names = ["-", "DESC", "LAND", "HOP", "RUN", "LJTO", "LJASC", "HOPAIR", "F2GND", "P1AIR"]
m = np.flatnonzero(tr["episode"] == e)
print(f"call {call} ep {e} max {res['episodes'][e]['max_x']}")
print("step    x row dxp zone    S3 a_pref3 rec  | " + " ".join(f"{u:6d}" for u in units))
for i in m:
    x = tr["x_before"][i]
    if not 925 <= x <= 1110 or i not in pos:
        continue
    k = pos[i]
    q = c["q"][k]
    print(f"{tr['step'][i]:4d} {x:5d} {z['mario_row_bottom'][i]:3d} {z['dx_prev'][i]:3.0f} {names[zone[i]]:6s} "
          f"{SHORT[int(q.argmax())]:4s} {apref(q):+6.2f} {SHORT[tr['action'][i]]:4s}{'*' if tr['random'][i] else ' '}| "
          + " ".join(f"{c['pre'][k, u]:6.2f}" for u in units))
