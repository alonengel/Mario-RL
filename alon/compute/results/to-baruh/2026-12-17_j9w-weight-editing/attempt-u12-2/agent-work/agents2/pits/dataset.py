"""Collect all recorded states (calls 0,1,2) with labels useful for pit analysis -> data.npz in this folder.

Per row: call, ep, step, x, action, random, exact, feet (tracker bottom row), phase code, pit edge columns:
  p1 = picture column of the left edge of pit 1 (x 1104) computed from x and the measured camera
  p2 = same for pit 2 (x 1376)
camera: in the pit region the visible pit edges give the camera; elsewhere cam = x - 125 (median offset measured
from visible pits, see camcheck.py), which is right while Mario runs at full speed.
Also: dist1 = x - 1104, dist2 = x - 1376 (Mario's x relative to the pit edges).
"""
from pathlib import Path

import numpy as np

from camcheck import pit_runs
from common import trace

HERE = Path(__file__).resolve().parent
COLPX = 256.0 / 84.0
rows = {k: [] for k in ("call", "ep", "step", "x", "action", "random", "feet", "cam", "camsrc", "tidx")}
for call in (0, 1, 2):
    t = trace(call)
    tr = np.load(HERE / f"track_{call}.npz")
    ep, x, pic = t["episode"], t["x_before"], t["picture"]
    N = len(x)
    cam = np.full(N, np.nan)
    src = np.zeros(N, int)
    for i in range(N):
        if not (850 <= x[i] <= 1600):
            continue
        best = None
        for (c0, c1) in pit_runs(pic[i]):
            w = c1 - c0 + 1
            if c0 > 0 and c1 < 83:
                if 9 <= w <= 12:
                    best = 1104 - c0 * COLPX + 1.5
                elif 14 <= w <= 17:
                    best = 1376 - c0 * COLPX + 1.5
            elif c0 == 0 and c1 < 83 and w >= 2:   # right part of a pit at the left border
                # right edge of pit 1 at 1136, pit 2 at 1424
                for lvl, width in ((1136, 32), (1424, 48)):
                    cand = lvl - (c1 + 1) * COLPX
                    if abs(cand - (x[i] - 125)) < 40:
                        best = cand
            elif c1 == 83 and c0 > 0 and w >= 2:     # left edge visible at the right border
                for lvl in (1104, 1376):
                    cand = lvl - c0 * COLPX + 1.5
                    if abs(cand - (x[i] - 125)) < 40:
                        best = cand
        if best is not None:
            cam[i] = best
            src[i] = 1
    # fill gaps per episode: keep the camera monotone, otherwise use x - 125 bounded by the last measurement
    for e in np.unique(ep):
        m = np.flatnonzero(ep == e)
        last = -1e9
        for i in m:
            if not (850 <= x[i] <= 1600):
                continue
            if np.isnan(cam[i]):
                cam[i] = max(last, x[i] - 125.0)
                src[i] = 0
            cam[i] = max(cam[i], last)
            last = cam[i]
    sel = np.flatnonzero((x >= 850) & (x <= 1600))
    for k, v in (("call", np.full(len(sel), call)), ("ep", ep[sel]), ("step", t["step"][sel]), ("x", x[sel]),
                 ("action", t["action"][sel]), ("random", t["random"][sel]), ("feet", tr["bottom"][sel]),
                 ("cam", cam[sel]), ("camsrc", src[sel]), ("tidx", sel)):
        rows[k].append(v)
D = {k: np.concatenate(v) for k, v in rows.items()}
D["p1"] = (1104 - D["cam"]) / COLPX
D["p2"] = (1376 - D["cam"]) / COLPX
D["mcol"] = (D["x"] - D["cam"]) / COLPX
np.savez(HERE / "data.npz", **D)
print("rows", len(D["x"]), "camera from pits:", D["camsrc"].sum())
print("Mario screen col (x-cam)/3.05: median %.1f p5 %.1f p95 %.1f" % tuple(np.nanpercentile(D["mcol"], [50, 5, 95])))
