"""try7b = try7 + the 'hold A' unit on unit 329 from step 6 (relu(pre329 - 2), +0.3 on R+A, R+A+B, A).
In step 6 its effect in the flight over pipe 2 was nil, but in slow starts of the level (where unit 329 is
slightly active while the first jump is being cut short) it kept the first jump held, and episodes 8 and 27
then passed the first goomba for the first time."""
import numpy as np
from bands import spare_units

base = dict(np.load("base.npz"))
w = {k: v.copy() for k, v in np.load("work/try7.npz").items()}
used = [u for u in range(512) if not np.array_equal(w["7.weight"][u], base["7.weight"][u])]
u = spare_units(base, 1, skip=used)[0]
print("new unit:", u)
w["7.weight"][u] = base["7.weight"][329]
w["7.bias"][u] = np.float32(float(base["7.bias"][329]) - 2.0)
w["9.weight"][:, u] = 0
for a in (2, 4, 5):
    w["9.weight"][a, u] = np.float32(0.3)
w = {k: v.astype(np.float32) for k, v in w.items()}
np.savez("work/try7b.npz", **w)
print("saved work/try7b.npz")
