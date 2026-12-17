"""Behaviour on the ground in the run-up zones of pipes 3/4 by x, and take-off position vs outcome.
Usage: python zone_ground.py CALL"""
import sys
import numpy as np
from common import load, SHORT, HOLDS_A, HERE

call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
res, tr, z = load(call)
xb = tr["x_before"]
og = z["on_ground"].astype(bool)
J = dict(np.load(HERE / f"jumps_{call:03d}.npz"))
for name, lo, hi, BX in (("p3", 640, 723, 722), ("p4", 800, 899, 898)):
    print(f"\n== {name}: ground take-offs (row0 >= 66) by distance to the blocking x {BX} ==")
    sel = [t for t in range(len(J["i"])) if J["pipe"][t] == name and J["row0"][t] >= 66 and lo <= J["x0"][t] <= hi
           and J["outcome"][t] in ("cleared", "blocked", "died")]
    for t in sorted(sel, key=lambda t: J["x0"][t]):
        print(f"  d {BX - J['x0'][t]:3d} x0 {J['x0'][t]:4d} dx_prev {J['dx_prev'][t] if 'dx_prev' in J else J['dxp'][t]:3.0f} "
              f"hold {J['n_hold'][t]:2d} apex {J['apex_row'][t]:3d} {J['outcome'][t]:8s} ep {J['ep'][t]} s {J['step'][t]}")
    print(f"  on-ground, not stuck (qmax>=5), greedy rows by x-bin: a_pref mean, frac greedy holds A, n")
    for a in range(lo, hi, 10):
        m = og & (xb >= a) & (xb < a + 10) & (z["qmax"] >= 5) & ~tr["random"]
        if m.sum() >= 3:
            print(f"   x {a}-{a+9}: n {m.sum():3d} a_pref {z['a_pref'][m].mean():+5.2f} greedyA {z['greedy_holds_A'][m].mean():.2f} "
                  f"| prev held A {np.mean(z['a_held_prev'][m] == 1):.2f} | jump_start {z['jump_start'][m].sum()}")
