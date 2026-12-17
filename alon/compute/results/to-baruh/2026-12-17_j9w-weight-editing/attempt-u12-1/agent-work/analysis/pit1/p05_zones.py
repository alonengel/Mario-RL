"""Zone labels for every valid row of calls 0-4 (pit-1 approach), saved to zones.npz.

Uses approaches.json (p04) for the pipe-4 landing and take-offs. Per call, an int8 array `zone` over trace rows:
  0 other
  1 DESC   airborne, x 940-1010, before the pipe-4 landing (descent from pipe 4)
  2 LAND   ground level (feet 70-74), from the pipe-4 landing up to (excluding) the first take-off, x < 1000
  3 HOP    a take-off decision with d > 101 (x < 999) after the landing (network or random)
  4 RUN    ground level, A released or held, x >= 1000 up to (excluding) the long-jump take-off
  5 LJTO   the long-jump take-off decision (first take-off with d <= 101)
  6 LJASC  airborne rows of the long jump from k1 until the release (A held, rising)
  7 HOPAIR airborne rows after a hop until its landing
  8 F2GND  ground rows with A held after a hop landing (before x 1104)
  9 PIT1AIR airborne rows of the long jump after the release until x 1180
Also saves for each call: is_pit1_game (rows of games that reach x 944).
Usage: python p05_zones.py
"""
import json

import numpy as np

from p1lib import HERE, CALLS, load, HOLDS_A

recs = json.loads((HERE / "approaches.json").read_text())
out = {}
for call in CALLS:
    res, tr, z = load(call)
    ep, st, xb, act = tr["episode"], tr["step"], tr["x_before"], tr["action"]
    rb = z["mario_row_bottom"]
    zone = np.zeros(len(ep), np.int8)
    for rec in [r for r in recs if r["call"] == call]:
        e = rec["ep"]
        m = np.flatnonzero(ep == e)
        steps = st[m]
        L0 = m[np.flatnonzero((xb[m] == rec["L0_x"]) & (xb[m] >= 944))[0]]
        kL0 = np.flatnonzero(m == L0)[0]
        # DESC: airborne rows x 940-1010 before L0 (after the last row with x < 940)
        for k in range(kL0):
            i = m[k]
            if 940 <= xb[i] <= 1010 and 0 <= rb[i] <= 69:
                zone[i] = 1
        tks = rec["takeoffs"]
        lj = next((t for t in tks if t["d"] <= 101), None)
        hops = [t for t in tks if t["d"] > 101]
        idx_of = {int(st[i]): i for i in m}
        lj_row = idx_of[lj["step"]] if lj else None
        end_k = np.flatnonzero(m == lj_row)[0] if lj_row is not None else len(m)
        for k in range(kL0, end_k):
            i = m[k]
            if 70 <= rb[i] <= 74 and xb[i] < 1104:
                if xb[i] < 1000:
                    zone[i] = 2
                else:
                    zone[i] = 4
        for t in hops:
            i = idx_of[t["step"]]
            zone[i] = 3
            k = np.flatnonzero(m == i)[0] + 1
            while k < len(m) and not (70 <= rb[m[k]] <= 74) and 0 <= rb[m[k]] <= 69:
                zone[m[k]] = 7
                k += 1
            if t["Aheld_land"]:
                while k < len(m) and 70 <= rb[m[k]] <= 74 and xb[m[k]] < 1104 and HOLDS_A[act[m[k - 1]]]:
                    zone[m[k]] = 8
                    k += 1
        if lj_row is not None:
            zone[lj_row] = 5
            k = np.flatnonzero(m == lj_row)[0] + 1
            nh = lj["hold"]
            for kk in range(k, min(len(m), k + nh - 1)):
                zone[m[kk]] = 6
            kk = k + nh - 1
            while kk < len(m) and xb[m[kk]] <= 1180 and not (70 <= rb[m[kk]] <= 74):
                zone[m[kk]] = 9
                kk += 1
    out[f"zone_{call}"] = zone
    names = ["other", "DESC", "LAND", "HOP", "RUN", "LJTO", "LJASC", "HOPAIR", "F2GND", "PIT1AIR"]
    print(f"call {call}: " + ", ".join(f"{names[k]} {int((zone == k).sum())}" for k in range(1, 10)))
np.savez(HERE / "zones.npz", **out)
