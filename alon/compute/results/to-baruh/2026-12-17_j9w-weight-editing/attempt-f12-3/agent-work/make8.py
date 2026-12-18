"""Step 8 candidate = step 7
  + the hold unit on unit 329: relu(pre329 - 2), +0.3 on R+A, R+A+B, A   (keeps the first jump of slow starters)
  + take-off band [9, 14.5] on sigma made deeper: 5.0 instead of 3.5       (largest preference seen there: +4.1)
Built from base.npz so that every number is visible."""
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
units = spare_units(base, 19)
print("spare units used:", units)
A_ACTIONS = (2, 4, 5, 7, 9)
add_band(w, units[0:4], 42.0, 44.5, 20.0, A_ACTIONS)      # standing at a pipe (step 3)
add_band(w, units[4:8], 50.0, 53.0, 20.0, A_ACTIONS)      # standing at a pipe (step 3)
add_band(w, units[8:12], 0.0, 8.0, 2.6, A_ACTIONS)        # re-arm band (steps 4, 7)
add_band(w, units[12:16], 8.0, 14.5, 5.0, A_ACTIONS)      # take-off delay between pipes 1 and 2 (step 7), deeper
d = units[16]                 # hold unit on sigma: relu(sigma - 14) (step 4)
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
h = units[18]                 # hold unit on unit 329: relu(pre329 - 2)
W7[h] = base["7.weight"][329]
b7[h] = np.float32(float(base["7.bias"][329]) - 2.0)
W9[:, h] = 0
for a in (2, 4, 5):
    W9[a, h] = np.float32(0.3)
w = {key: v.astype(np.float32) for key, v in w.items()}
np.savez("work/try8.npz", **w)
for key in w:
    n = int((w[key] != base[key]).sum())
    if n:
        print(key, "changed entries vs base:", n)
