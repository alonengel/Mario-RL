"""Step 6 = step 5 + hold the jump button through the flight over pipe 2.
A spare hidden unit computes relu(pre329 - 2) (unit 329 = the pipe-2 flight unit: 4-16 from x 600 to 655,
~0 after x 670) and adds 0.3 per unit to the three actions that hold A without going left: R+A, R+A+B, A."""
import numpy as np
from bands import spare_units

base = dict(np.load("base.npz"))
w = {k: v.copy() for k, v in np.load("log/steps/05/network.npz").items()}
used = [u for u in range(512) if not np.array_equal(w["7.weight"][u], base["7.weight"][u])]
u = spare_units(base, 1, skip=used)[0]
print("already used spare units:", used, "-> new unit:", u)
w["7.weight"][u] = base["7.weight"][329]
w["7.bias"][u] = np.float32(float(base["7.bias"][329]) - 2.0)
w["9.weight"][:, u] = 0
for a in (2, 4, 5):
    w["9.weight"][a, u] = np.float32(0.3)
w = {k: v.astype(np.float32) for k, v in w.items()}
np.savez("work/try6.npz", **w)
for k in w:
    n = int((w[k] != base[k]).sum())
    if n:
        print(k, "changed entries vs base:", n)
