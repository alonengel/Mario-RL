"""Gap-3-4 traversals (pipe-3 top -> landing in the gap -> jump over the gap-3-4 Goombas -> pipe 4), calls 4 and 5,
for every game that reached x 736. Per traversal: recorded Left actions on the pipe-3 top / descent (x 736-800,
feet <= 66 or on the pipe top), U12-decided rows there (on the recorded observation), landing (first ground row,
feet 70-74, x >= 776 after being on/above the pipe), speed and A held at the landing, detected Goomba distance at the
landing (pairs/goomba.py), first take-off after the landing (x, dc1), outcome (passed = reached x 944).
Usage: python work/analysis/critic3/q11_gap34.py"""
import sys

import numpy as np

from q00_lib import load, full_rows, SH, HA, HL, edit_term, ROOT

sys.path.insert(0, str(ROOT / "work" / "analysis" / "pairs"))
from goomba import goombas  # noqa: E402

for call in (4, 5):
    res, tr, z = full_rows(call)
    d = load(call)
    q4 = d["Q_try4"].astype(np.float64)
    g4 = q4.argmax(1)
    g0 = (q4 - edit_term(d, "U12")).argmax(1)
    u_rows = {int(d["rows"][i]) for i in np.flatnonzero((g0 != g4) & ~d["random"])}
    ep, st, xb, act, rnd = tr["episode"], tr["step"], tr["x_before"], tr["action"], tr["random"].astype(bool)
    rb = z["mario_row_bottom"]
    print(f"\n===== call {call}")
    npass = 0
    ntot = 0
    for e in range(30):
        m = np.flatnonzero(ep == e)
        if xb[m].max() < 736:
            continue
        k0 = np.flatnonzero(xb[m] >= 730)[0]
        mm = m[k0:]
        lefts = [f"{SH[act[i]]}{'*' if rnd[i] else ''}@{xb[i]}" for i in mm if 736 <= xb[i] <= 800 and HL[act[i]]
                 and rb[i] <= 66]
        u12 = [f"@{xb[i]}" for i in mm if int(i) in u_rows and xb[i] <= 800]
        land = None
        for i in mm:
            if xb[i] >= 776 and 70 <= rb[i] <= 74:
                land = i
                break
        passed = xb[m].max() >= 944
        ntot += 1
        npass += passed
        if land is None:
            print(f"  e{e:2d} {'PASSED' if passed else 'died  '} max {res['episodes'][e]['max_x']}: no landing found; "
                  f"lefts {lefts} U12 {u12}")
            continue
        gs = goombas(tr["picture"][land], int(z["camera_x"][land]), z["mario_col_pred"][land])
        dcs = [round(cx - xb[land] - 8) for cx, nb, nd in gs if cx - xb[land] - 8 > -20]
        to = None
        for i in m[np.flatnonzero(m == land)[0]:]:
            if i > m[0] and HA[act[i]] and not HA[act[i - 1]] and 70 <= rb[i] <= 74:
                gs2 = goombas(tr["picture"][i], int(z["camera_x"][i]), z["mario_col_pred"][i])
                d2 = [round(cx - xb[i] - 8) for cx, nb, nd in gs2 if cx - xb[i] - 8 > -20]
                to = (int(xb[i]), d2[:1], SH[act[i]] + ("*" if rnd[i] else ""))
                break
        print(f"  e{e:2d} {'PASSED' if passed else 'died  '} max {res['episodes'][e]['max_x']:4d} | pipe-3 lefts {lefts} | "
              f"U12 {u12} | landing x {xb[land]} speed {xb[land] - xb[land - 1]} A-held {int(HA[act[land - 1]])} "
              f"dc {dcs} | first take-off {to}")
    print(f"  passed {npass}/{ntot}")
