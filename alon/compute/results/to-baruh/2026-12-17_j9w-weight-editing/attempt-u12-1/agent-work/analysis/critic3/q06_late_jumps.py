"""Every recorded ground take-off attempt at the post-pit-2 pair (x 1440-1540), calls 0-5: recorded action holds A,
A released in the previous decision, feet row 70-74 (ground). Prints dc1/dc2 (pairs/goomba.py), speed before, the hold
length, whether the jump actually rose (feet 2 decisions later), the outcome (passed = episode max x > 1560) and the
death x. Purpose: what a take-off at dc1 <= 30 is worth (game 1 of call 5 lost one at dc1 20 to G1R).
Usage: python work/analysis/critic3/q06_late_jumps.py"""
import sys

import numpy as np

from q00_lib import full_rows, SH, HA, ROOT

sys.path.insert(0, str(ROOT / "work" / "analysis" / "pairs"))
from goomba import goombas  # noqa: E402

rows = []
seen = set()
for call in range(6):
    res, tr, z = full_rows(call)
    ep, st, xb, act, rnd = tr["episode"], tr["step"], tr["x_before"], tr["action"], tr["random"].astype(bool)
    rb = z["mario_row_bottom"]
    for i in np.flatnonzero((xb >= 1440) & (xb < 1540)):
        if i == 0 or ep[i - 1] != ep[i] or not HA[act[i]] or HA[act[i - 1]] or not (70 <= rb[i] <= 74):
            continue
        e = int(ep[i])
        key = (e, int(st[i]), int(xb[i]), tr["picture"][i].tobytes())
        if key in seen:  # identical state replayed in an earlier call
            continue
        seen.add(key)
        gs = goombas(tr["picture"][i], int(z["camera_x"][i]), z["mario_col_pred"][i])
        dcs = [cx - xb[i] - 8 for cx, nb, nd in gs if cx - xb[i] - 8 > -20]
        hold, j = 0, i
        while j < len(ep) and ep[j] == e and HA[act[j]]:
            hold += 1
            j += 1
        rose = (i + 2 < len(ep) and ep[i + 2] == e and 0 <= rb[i + 2] < rb[i] - 3)
        mx = res["episodes"][e]["max_x"]
        rows.append((call, e, int(st[i]), int(xb[i]), dcs, int(xb[i] - xb[i - 1]), hold, rose, bool(rnd[i]),
                     SH[act[i]], mx))
print("call ep step x | dc (Goombas ahead) | speed before | hold | rose | random | action | outcome (max x)")
for r in sorted(rows, key=lambda r: (r[4][0] if r[4] else 999)):
    c, e, s, x, dcs, sp, hold, rose, rnd, a, mx = r
    print(f"c{c} e{e:2d} s{s:3d} x{x} | dc {' '.join(f'{v:+.0f}' for v in dcs):12s} | dx {sp:3d} | hold {hold} | "
          f"rose {int(rose)} | {'random' if rnd else 'net   '} | {a:>3s} | {'PASSED' if mx > 1560 else 'died'} ({mx})")
