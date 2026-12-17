"""Units active in the last K decisions of games that died in [X0,X1], vs decisions in the same x range of games that passed.
python deathunits.py CALLDIR[,CALLDIR] X0 X1 K"""
import json
import sys

import numpy as np

x0, x1, K = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
dead, live = [], []
for d in sys.argv[1].split(","):
    t = np.load(f"{d}/trace.npz")
    res = json.load(open(f"{d}/result.json"))
    for r in res["episodes"]:
        rows = np.flatnonzero(t["episode"] == r["episode"])
        H = t["hidden"][rows].astype(np.float32)
        xs = t["x_before"][rows]
        if x0 <= r["max_x"] <= x1 and r["end"] == "died":
            dead.extend(H[-K:])
        elif r["max_x"] > x1 + 30:
            m = (xs >= x0 - 30) & (xs <= x1)
            live.extend(H[m])
dead, live = np.array(dead), np.array(live)
print(f"dead-window decisions {len(dead)}, passing decisions in range {len(live)}")
alive = np.flatnonzero(np.concatenate([dead, live]).max(0) > 0)
sep = np.percentile(dead, 25, axis=0) - np.percentile(live, 90, axis=0)
o = alive[np.argsort(-sep[alive])][:10]
for h in o:
    print(f"h{h:3d}  dead: p25 {np.percentile(dead[:, h], 25):5.1f} mean {dead[:, h].mean():5.1f} frac>0 {(dead[:, h] > 0).mean():.2f} | "
          f"pass: p90 {np.percentile(live[:, h], 90):5.1f} mean {live[:, h].mean():5.1f} frac>0 {(live[:, h] > 0).mean():.2f}")
