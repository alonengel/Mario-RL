"""Per-decision state-table dump. Usage: python statedump.py CALL EP FROM TO"""
import sys
import numpy as np
from util import NAMES

call, ep, lo, hi = map(int, sys.argv[1:5])
z = dict(np.load(f"work/analysis/state/state_{call:03d}.npz"))
m = np.flatnonzero((z["episode"] == ep) & (z["step"] >= lo) & (z["step"] < hi))
for i in m:
    print(f"s{z['step'][i]:4d} x {z['x_before'][i]:5d} dx {z['dx'][i]:5.1f} feet {z['mario_row_bottom'][i]:3d} "
          f"gnd {int(z['on_ground'][i])} air {int(z['airborne'][i])} Aprev {int(z['a_held_prev'][i]):2d} "
          f"canjump {int(z['can_jump'][i])} jstart {int(z['jump_start'][i])} act {NAMES[z['action'][i]]:6s}"
          f"{'*' if z['random'][i] else ' '} a_pref {z['a_pref'][i]:+.2f}")
