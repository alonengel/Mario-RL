"""List the SC ground-to-ground jumps (from s5_paired.npz) with episode, positions, x, regime, actions."""
import numpy as np
from ld_common import load, NAMES, HAS_A, HERE

d = load(features=False, hidden=False)
z = np.load(HERE / "s5_paired.npz")
J = z["J"]
for up1, up2, lastup, land, fg, pre in J:
    e = d["ep"][up1]
    acts = " ".join(NAMES[a] for a in d["act"][up1 - 1:fg + 2])
    print(f"e{e:2d} pos {d['pos'][up1]:4d}-{d['pos'][fg]:4d} x {d['x'][up1]:4d}->{d['x'][fg]:4d} m {d['m'][land]:3d} "
          f"reg {'LMH'[d['reg'][land]]} Qmax(L) {d['qmax'][land]:6.1f} | ascent {lastup - up1 + 1} descent {land - lastup} | "
          f"A@LAND {int(HAS_A[d['act'][land]])} A@FG {int(HAS_A[d['act'][fg]])} | {acts}")
