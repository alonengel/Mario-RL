"""Step 7 = step 5 (the step-6 unit is dropped) with the low bands on sigma = pre349 + pre322 changed:
  sigma in [1, 8]     : A actions -2.6   (was -3.5)
  sigma in [9, 14.5]  : A actions -3.5   (new: no take-off while Mario runs between pipes 1 and 2, x < ~545)
Everything else as in step 5: steps 1-2 weights, hold unit relu(sigma - 14), pipe bands [43, 44.5] and [51, 53],
no left actions in the flight over pipe 2 (unit 354).  Built from base.npz so that every number is visible."""
import numpy as np
from bands import add_band, spare_units, SRC

base = dict(np.load("base.npz"))
w = {k: v.copy() for k, v in base.items()}
W7, b7, W9 = w["7.weight"], w["7.bias"], w["9.weight"]
for u in (349, 322):          # steps 1 and 2
    W9[1, u] += np.float32(0.07)
    W9[3, u] += np.float32(0.07)
    W9[4, u] += np.float32(0.07)
    W9[2, u] += np.float32(0.12)
units = spare_units(base, 18)
print("spare units used:", units)
A_ACTIONS = (2, 4, 5, 7, 9)
add_band(w, units[0:4], 42.0, 44.5, 20.0, A_ACTIONS)      # standing at a pipe (step 3)
add_band(w, units[4:8], 50.0, 53.0, 20.0, A_ACTIONS)      # standing at a pipe (step 3)
add_band(w, units[8:12], 0.0, 8.0, 2.6, A_ACTIONS)        # re-arm band (step 4), shallower
add_band(w, units[12:16], 8.0, 14.5, 3.5, A_ACTIONS)      # new: take-off delay between pipes 1 and 2
d = units[16]                 # hold unit: relu(sigma - 14) (step 4)
W7[d] = (W7[SRC[0]].astype(np.float64) + W7[SRC[1]].astype(np.float64)).astype(np.float32)
b7[d] = np.float32(float(b7[SRC[0]]) + float(b7[SRC[1]]) - 14.0)
W9[:, d] = 0
W9[2, d] = np.float32(0.2)
W9[4, d] = np.float32(0.2)
k = units[17]                 # no left actions in the flight over pipe 2 (step 5)
W7[k] = base["7.weight"][329]
b7[k] = np.float32(float(base["7.bias"][329]) - 9.0)
W9[:, k] = 0
for a in (6, 7, 8, 9):
    W9[a, k] = np.float32(-0.5)
w = {key: v.astype(np.float32) for key, v in w.items()}
np.savez("work/try7.npz", **w)
for key in w:
    n = int((w[key] != base[key]).sum())
    if n:
        print(key, "changed entries vs base:", n)
