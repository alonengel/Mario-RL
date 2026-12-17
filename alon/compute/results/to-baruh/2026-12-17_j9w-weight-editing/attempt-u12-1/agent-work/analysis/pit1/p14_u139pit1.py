"""Unit 139 (full pre-activation and its MARIO / SCENE / REST cell parts) along the pit-1 approaches.

Usage: python p14_u139pit1.py [CALL ...]   (default: all calls)
For every approach game: rows x 940-1110 with feet row, dy, state landing flag, zone, step-3 greedy/a_pref, recorded
action, pre139 and its parts. Then a summary over zones and over 'landing frames' (state landing flag) in x 944-1100.
"""
import sys

import numpy as np

from p1lib import HERE, CALLS, cache, load, SHORT, apref

calls = [int(a) for a in sys.argv[1:]] or list(CALLS)
parts = np.load(HERE / "u139parts.npz")
zz = np.load(HERE / "zones.npz")
names = ["-", "DESC", "LAND", "HOP", "RUN", "LJTO", "LJASC", "HOPAIR", "F2GND", "P1AIR"]
acc = {k: [] for k in names}
accl = []
for call in calls:
    c = cache(call)
    res, tr, z = load(call)
    pos = {r: i for i, r in enumerate(c["rows"])}
    zone = zz[f"zone_{call}"]
    for e in np.unique(tr["episode"]):
        m = np.flatnonzero(tr["episode"] == e)
        if tr["x_before"][m].max() < 944:
            continue
        print(f"\n--- call {call} ep {e} max {res['episodes'][e]['max_x']}")
        print(" step    x row  dy L zone    S3  a_pref rec  | pre139  mario  scene   rest")
        for i in m:
            x = tr["x_before"][i]
            if not 940 <= x <= 1110 or i not in pos:
                continue
            k = pos[i]
            q = c["q"][k]
            mo, sc, re, to = (parts[f"{p}_{call}"][k] for p in ("mario", "scene", "rest", "total"))
            lf = bool(z["landing"][i])
            print(f"{tr['step'][i]:5d} {x:4d} {z['mario_row_bottom'][i]:3d} {z['dy'][i]:3.0f} {'L' if lf else '.'} "
                  f"{names[zone[i]]:6s} {SHORT[int(q.argmax())]:4s} {apref(q):+6.2f} {SHORT[tr['action'][i]]:4s}"
                  f"{'*' if tr['random'][i] else ' '}| {to:6.2f} {mo:6.2f} {sc:6.2f} {re:6.2f}")
            acc[names[zone[i]]].append((to, mo))
            if lf and 944 <= x <= 1100:
                accl.append((to, mo, zone[i]))
print("\nsummary (pre139 total / mario part): zone n, median, max")
for k, v in acc.items():
    if v:
        v = np.array(v)
        print(f"  {k:7s} n={len(v):4d} total med {np.median(v[:, 0]):6.2f} max {v[:, 0].max():6.2f} | mario med "
              f"{np.median(v[:, 1]):6.2f} max {v[:, 1].max():6.2f}")
