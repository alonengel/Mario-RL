"""For A-action decisions with h122 active: (Q_chosen - Q_Rb)/h122 = the c that would flip it, split by outcome.
Uses the recorded network's Q.  python h122safety.py CALLDIR[,CALLDIR]"""
import json
import sys

import numpy as np

HAS_A = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
rows = []
for d in sys.argv[1].split(","):
    t = np.load(f"{d}/trace.npz")
    res = json.load(open(f"{d}/result.json"))
    died = {r["episode"]: r["max_x"] for r in res["episodes"]}
    h = t["hidden"][:, 122].astype(np.float32)
    for i in np.flatnonzero((h > 2) & HAS_A[t["action"]] & ~t["random"]):
        x = t["x_before"][i]
        c = (t["q"][i, t["action"][i]] - t["q"][i, 3]) / h[i]
        zone = "goomba1" if 230 <= x <= 330 else ("p3-p4" if 740 <= x <= 860 else "other")
        fate = "died_here" if (zone == "goomba1" and died[t["episode"][i]] < 340) else "ok"
        rows.append((zone, fate, c, x, d[-3:], t["episode"][i]))
for zone in ("goomba1", "p3-p4", "other"):
    for fate in ("ok", "died_here"):
        v = np.array([r[2] for r in rows if r[0] == zone and r[1] == fate])
        if len(v):
            print(f"{zone:8s} {fate:9s} n={len(v):4d}  flip-c quantiles min/5/25/50: {v.min():.3f} {np.percentile(v, 5):.3f} {np.percentile(v, 25):.3f} {np.median(v):.3f}"
                  f"   frac < 0.12: {np.mean(v < 0.12):.1%}")
low = sorted([r for r in rows if r[1] == "ok" and r[2] < 0.12], key=lambda r: r[2])[:12]
for r in low:
    print("  low-c ok decision:", r[4], "ep", r[5], "x", r[3], r[0], f"c={r[2]:.3f}")
