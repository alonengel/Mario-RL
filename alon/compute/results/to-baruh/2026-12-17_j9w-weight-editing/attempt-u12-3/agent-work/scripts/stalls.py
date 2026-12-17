"""Stall statistics at tall-pipe faces for several calls: decisions spent within 6 px of a face (594/722/898) on the
ground (x not increasing), how many games, L-family decisions near pipes, deaths during stalls. python stalls.py CALL..."""
import sys

import numpy as np

from common import load_trace

FACES = np.array([594, 722, 898])
for c in map(int, sys.argv[1:]):
    t, res = load_trace(c)
    ep, x, act = t["episode"], t["x_before"], t["action"]
    near = np.abs(x[:, None] - FACES[None]).min(1) <= 6
    stall_rows = 0
    games = set()
    deaths_in_stall = 0
    long_stalls = 0
    for r in res["episodes"]:
        e = r["episode"]
        rows = np.flatnonzero(ep == e)
        xe = x[rows]
        nr = near[rows]
        # stall = consecutive rows near a face with no x progress beyond +2
        run = 0
        for i in range(1, len(rows)):
            if nr[i] and xe[i] <= xe[i - 1] + 1:
                run += 1
                stall_rows += 1
                games.add(e)
            else:
                if run >= 30:
                    long_stalls += 1
                run = 0
        if run >= 30:
            long_stalls += 1
        if r["end"] == "died" and nr[-5:].all():
            deaths_in_stall += 1
    Lnear = np.isin(act, [6, 7, 8, 9]) & (np.abs(x[:, None] - FACES[None]).min(1) <= 60) & ~t["random"]
    print(f"call {c}: score {res['score']}: stall decisions {stall_rows} in {len(games)} games, stalls >= 30 decisions: "
          f"{long_stalls}, deaths at a face: {deaths_in_stall}, policy L-family decisions within 60 px of a face: {Lnear.sum()}")
