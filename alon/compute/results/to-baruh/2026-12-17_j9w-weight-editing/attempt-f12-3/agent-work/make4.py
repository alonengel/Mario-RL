"""Step 4 = step 3 with a fuller map from the no-scroll level sigma = pre349 + pre322 to 'hold A or not':
  sigma in [1, 8]            : A actions -3.5  (let go of A once when the screen stops scrolling)
  sigma > 14                 : R+A and R+A+B  +0.2 * (sigma - 14)  (hold the jump while not scrolling)
  sigma in [43, 44.5], [51, 53]: A actions -20 (as step 3, deeper because of the line above)
Built from base.npz so that every changed number is visible here."""
import numpy as np
from bands import add_band, spare_units, SRC

base = dict(np.load("base.npz"))
w = {k: v.copy() for k, v in base.items()}
W9 = w["9.weight"]
for u in (349, 322):          # steps 1 and 2
    W9[1, u] += np.float32(0.07)
    W9[3, u] += np.float32(0.07)
    W9[4, u] += np.float32(0.07)
    W9[2, u] += np.float32(0.12)
units = spare_units(base, 13)
print("spare units used:", units)
A_ACTIONS = (2, 4, 5, 7, 9)
add_band(w, units[0:4], 42.0, 44.5, 20.0, A_ACTIONS)
add_band(w, units[4:8], 50.0, 53.0, 20.0, A_ACTIONS)
add_band(w, units[8:12], 0.0, 8.0, 3.5, A_ACTIONS)
d = units[12]                 # hold unit: relu(sigma - 14)
W7, b7 = w["7.weight"], w["7.bias"]
W7[d] = (W7[SRC[0]].astype(np.float64) + W7[SRC[1]].astype(np.float64)).astype(np.float32)
b7[d] = np.float32(float(b7[SRC[0]]) + float(b7[SRC[1]]) - 14.0)
W9[:, d] = 0
W9[2, d] = np.float32(0.2)
W9[4, d] = np.float32(0.2)
w = {k: v.astype(np.float32) for k, v in w.items()}
np.savez("work/try4.npz", **w)
for k in w:
    n = int((w[k] != base[k]).sum())
    if n:
        print(k, "changed entries vs base:", n)
