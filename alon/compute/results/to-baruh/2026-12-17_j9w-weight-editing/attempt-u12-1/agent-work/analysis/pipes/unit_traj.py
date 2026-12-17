"""Activation of chosen units along decision ranges.
Usage: python unit_traj.py CALL U1,U2,... EP:FROM:TO [EP:FROM:TO ...]"""
import sys
import numpy as np
from common import load, SHORT

call = int(sys.argv[1])
units = [int(u) for u in sys.argv[2].split(",")]
specs = [tuple(map(int, a.split(":"))) for a in sys.argv[3:]]
res, tr, z = load(call)
ep, st, act, rnd, xb = tr["episode"], tr["step"], tr["action"], tr["random"], tr["x_before"]
H = tr["hidden"].astype(np.float32)
print("  ep  step   x  rowB act    a_pref | " + " ".join(f"{u:>6d}" for u in units))
for e, f, t in specs:
    for i in np.flatnonzero((ep == e) & (st >= f) & (st <= t)):
        fl = ("G" if z["on_ground"][i] else " ") + ("J" if z["jump_start"][i] else " ")
        print(f"  {e:2d} {st[i]:5d} {xb[i]:4d} {z['mario_row_bottom'][i]:4d} {SHORT[act[i]]:4s}{'*' if rnd[i] else ' '}{fl} {z['a_pref'][i]:+6.2f} | "
              + " ".join(f"{H[i, u]:6.2f}" for u in units))
    print()
