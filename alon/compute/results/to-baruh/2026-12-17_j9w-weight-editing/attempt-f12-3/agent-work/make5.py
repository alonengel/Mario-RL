"""Step 5 = step 4 + no air brake over pipe 2.
Unit 329 is strongly active only in the flight over pipe 2 (11.7-16.9 at 26 of the 30 brake decisions there;
at most 8.6 at any 'left' decision earlier in the level). A spare hidden unit computes relu(pre329 - 9) and
takes 0.5 per unit off the four 'left' actions (L, L+A, L+B, L+A+B)."""
import numpy as np
from bands import spare_units

base = dict(np.load("base.npz"))
w = {k: v.copy() for k, v in np.load("log/steps/04/network.npz").items()}
used = [u for u in range(512) if not np.array_equal(w["7.weight"][u], base["7.weight"][u])]
u = spare_units(base, 1, skip=used)[0]
print("already used spare units:", used, "-> new unit:", u)
w["7.weight"][u] = base["7.weight"][329]
w["7.bias"][u] = np.float32(float(base["7.bias"][329]) - 9.0)
w["9.weight"][:, u] = 0
for a in (6, 7, 8, 9):
    w["9.weight"][a, u] = np.float32(-0.5)
w = {k: v.astype(np.float32) for k, v in w.items()}
np.savez("work/try5.npz", **w)
for k in w:
    n = int((w[k] != base[k]).sum())
    if n:
        print(k, "changed entries vs base:", n)
