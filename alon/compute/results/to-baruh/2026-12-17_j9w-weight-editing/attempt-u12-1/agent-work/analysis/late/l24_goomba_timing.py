"""Timing of the two high-brick Goombas relative to Mario, in every game that reached x 1150 (both calls).
From the merged object detections (l05/l06): first sighting of Goomba 1 (on the high row, x 1255-1290, bottom row <= 31),
its landing on the mid-block group (bottom row 46-50, x 1245-1275), its arrival at the group's left end (x <= 1234),
and the first sighting of Goomba 2 (high row, x >= 1295). Mario's x and the decision offset are printed for each event.
Usage: python work/analysis/late/l24_goomba_timing.py"""
import numpy as np
from latelib import load, HERE
from l06_tracks import merged

print("call ep | G1 seen: step (mario x, cam) | G1 on mid blocks: +k (mario x, ft) | G1 at left end: +k | G2 seen: +k (x) | outcome")
for call in (0, 1):
    res, tr, z = load(call)
    o = dict(np.load(HERE / f"objects_{call:03d}.npz"))
    for e in range(30):
        m = np.flatnonzero(tr["episode"] == e)
        if tr["x_before"][m].max() < 1150:
            continue
        ev = {}
        for i in m:
            k = np.flatnonzero(o["row"] == i)
            for t in merged(o, k):
                lx, top, bot, n = t[5], t[2], t[3], t[4]
                if n < 5:
                    continue
                if "g1" not in ev and 1255 <= lx <= 1290 and bot <= 31:
                    ev["g1"] = i
                if "g1" in ev and "land" not in ev and 1245 <= lx <= 1275 and 46 <= bot <= 50:
                    ev["land"] = i
                if "land" in ev and "end" not in ev and lx <= 1234 and 44 <= bot <= 52:
                    ev["end"] = i
                if "g2" not in ev and "g1" in ev and lx >= 1295 and bot <= 28 and i > ev["g1"]:
                    ev["g2"] = i
        if "g1" not in ev:
            print(f" c{call} e{e:2d}: no Goomba detected (max x {tr['x_before'][m].max()})")
            continue
        g = ev["g1"]
        s0 = tr["step"][g]

        def fmt(key, extra=True):
            if key not in ev:
                return "-"
            i = ev[key]
            return f"+{tr['step'][i] - s0} (x {tr['x_before'][i]}" + (f", ft {z['mario_row_bottom'][i]})" if extra else ")")
        print(f" c{call} e{e:2d} | s{s0} (x {tr['x_before'][g]}, cam {z['camera_x'][g]}) | {fmt('land')} | {fmt('end', False)} | "
              f"{fmt('g2', False)} | {res['episodes'][e]['max_x']} {res['episodes'][e]['end']}")
