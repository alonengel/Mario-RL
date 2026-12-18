"""Step 3 = step 2 + let go of A for a moment while standing at a pipe.
Two bands on the no-scroll level s: while s is in [43, 44.5] or [51, 53] (ramps 1 wide), Q of every action
that holds A drops by 8, so the best right action without A is taken for that decision."""
import numpy as np
from bands import add_band, spare_units

base = dict(np.load("base.npz"))
w = {k: v.copy() for k, v in np.load("log/steps/02/network.npz").items()}
units = spare_units(base, 8)
print("spare units used:", units)
A_ACTIONS = (2, 4, 5, 7, 9)
add_band(w, units[:4], 42.0, 44.5, 8.0, A_ACTIONS)
add_band(w, units[4:], 50.0, 53.0, 8.0, A_ACTIONS)
w = {k: v.astype(np.float32) for k, v in w.items()}
np.savez("work/try3.npz", **w)
for k in w:
    n = int((w[k] != base[k]).sum())
    if n:
        print(k, "changed entries vs base:", n)
