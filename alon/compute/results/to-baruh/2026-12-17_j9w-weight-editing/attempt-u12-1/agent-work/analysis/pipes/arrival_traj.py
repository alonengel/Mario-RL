"""Compact trajectories before the first arrival at a tall pipe, for manual classification.
Usage: python arrival_traj.py CALL BX [N_BEFORE] [N_AFTER]
Each line: step:x/feetrow/action(a_pref)[G=on_ground, J=jump_start, *=random]"""
import sys
import numpy as np
from common import load, SHORT

call, BX = int(sys.argv[1]), int(sys.argv[2])
nb = int(sys.argv[3]) if len(sys.argv) > 3 else 12
na = int(sys.argv[4]) if len(sys.argv) > 4 else 3
res, tr, z = load(call)
ep, st, act, rnd, xb = tr["episode"], tr["step"], tr["action"], tr["random"], tr["x_before"].astype(int)
for e in range(len(res["episodes"])):
    m = np.flatnonzero(ep == e)
    k = np.flatnonzero(xb[m] >= BX - 4)
    if not k.size:
        continue
    r = k[0]
    sel = m[max(0, r - nb): r + na + 1]
    items = []
    for i in sel:
        fl = ("G" if z["on_ground"][i] else "") + ("J" if z["jump_start"][i] else "") + ("*" if rnd[i] else "")
        items.append(f"{st[i]}:{xb[i]}/{z['mario_row_bottom'][i]}/{SHORT[act[i]]}({z['a_pref'][i]:+.1f}){fl}")
    print(f"ep {e:2d} [{res['episodes'][e]['end']} {res['episodes'][e]['max_x']}]: " + "  ".join(items))
    print()
