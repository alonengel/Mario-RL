"""The gap-2-3 Goomba's position as a function of t = decisions since the spawn decision (first decision with camera
>= 404), pooled over all games of calls 0-3 (only games where the Goomba was not yet stomped; detections stop after a
stomp). Prints median / min / max of the detected left edge per t, and the spread across games, to show that the
Goomba's path is the same in every game once t is counted from the camera trigger.
Usage: python work/analysis/gap23/g14_phase.py [TMAX]"""
import sys
import numpy as np
from g23lib import load, HERE

TMAX = int(sys.argv[1]) if len(sys.argv) > 1 else 130
vals = {t: [] for t in range(TMAX + 1)}
seen = set()
for call in (0, 1, 2, 3):
    res, tr, z = load(call)
    g = dict(np.load(HERE / f"goomba_{call:03d}.npz"))
    ep, st, cam = tr["episode"], tr["step"], z["camera_x"]
    for e in range(30):
        m = np.flatnonzero(ep == e)
        sp = m[cam[m] >= 404]
        if len(sp) == 0:
            continue
        s0 = st[sp[0]]
        for i in m:
            t = st[i] - s0
            if 0 <= t <= TMAX and np.isfinite(g["lx"][i]):
                key = (call, e, t)
                # calls 0-2 often replay the same game: count each (game, t, value) once
                k2 = (e, t, round(float(g["lx"][i])))
                if k2 in seen:
                    continue
                seen.add(k2)
                vals[t].append(g["lx"][i])
print(" t  n  median  min  max")
for t in range(TMAX + 1):
    v = np.array(vals[t])
    if len(v) == 0:
        continue
    print(f"{t:3d} {len(v):3d} {np.median(v):6.1f} {v.min():5.0f} {v.max():5.0f}")
