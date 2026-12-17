import numpy as np
w = dict(np.load("base.npz"))
W9 = w["9.weight"]
units = [322, 349, 432, 379, 367]
L, R = [6, 7, 8, 9], [1, 2, 3, 4]
for h in units:
    old = W9[:, h].copy()
    W9[L, h], W9[R, h] = old[R], old[L]
np.savez("work/e1_swap.npz", **w)
w = dict(np.load("base.npz")); W9 = w["9.weight"]
for h in units:
    W9[:, h] = W9[:, h].mean()
np.savez("work/e2_flat.npz", **w)
w = dict(np.load("base.npz"))
w["9.bias"][[6, 7, 8, 9]] -= np.float32(2.0)
np.savez("work/e3_leftpen.npz", **w)
