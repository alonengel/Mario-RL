"""Late zones: per call, games that entered / passed each zone, split by whether the recorded network chose a
(non-random) left action inside the zone. Also random left actions in the zone, and the death x.
Usage: python work/analysis/lateleft/ll03_zone_outcomes.py"""
import numpy as np
from lllib import load, LEFT, NAMES

LZ = [("pipe4-descent", 898, 990, 990), ("pit1", 990, 1140, 1140), ("block", 1140, 1290, 1290),
      ("pit2", 1290, 1440, 1440), ("gpair", 1440, 1560, 1560), ("far", 1560, 3200, 3200)]
tot = {}
for call in (0, 1, 2, 3):
    d = load(call)
    tr, res = d["tr"], d["res"]
    print(f"\n=== call {call}")
    for zn, lo, hi, passx in LZ:
        ent, pas, lines = 0, 0, []
        wl = [0, 0]
        nl = [0, 0]
        for e in range(30):
            mx = res["episodes"][e]["max_x"]
            r = np.flatnonzero(tr["episode"] == e)
            if mx < lo + 1:
                continue
            ent += 1
            ok = mx >= passx
            pas += ok
            rz = r[(tr["x_before"][r] >= lo) & (tr["x_before"][r] < hi)]
            g = tr["q"][rz].argmax(1)
            gl = rz[np.isin(g, LEFT) & ~tr["random"][rz]]
            rl = rz[np.isin(tr["action"][rz], LEFT) & tr["random"][rz]]
            if len(gl):
                wl[0] += 1
                wl[1] += ok
            else:
                nl[0] += 1
                nl[1] += ok
            lines.append(f"g{e}{'' if ok else '+'}:{len(gl)}{'r' + str(len(rl)) if len(rl) else ''}")
        tot.setdefault((zn, call), (ent, pas, wl, nl))
        print(f"  {zn:14s} entered {ent:2d} passed {pas:2d} | with greedy left {wl[1]}/{wl[0]} passed, without "
              f"{nl[1]}/{nl[0]} passed | " + " ".join(lines))
print("\n(g<e>+ = died in the zone; number = greedy-left decisions in the zone; rK = K random left actions)")
