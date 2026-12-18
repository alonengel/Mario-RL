"""Step 2 = step 1 + make R+A (right + jump held) the clear choice whenever the screen does not scroll.
Extra +0.05 on 9.weight[R+A, 349] and 9.weight[R+A, 322] (total +0.12 for R+A, +0.07 for R, R+B, R+A+B)."""
import numpy as np

base = dict(np.load("base.npz"))
w = dict(np.load("log/steps/01/network.npz"))
W9 = w["9.weight"].copy()
for u in (349, 322):
    W9[2, u] += np.float32(0.05)
w["9.weight"] = W9.astype(np.float32)
np.savez("work/try2.npz", **w)
d = W9 - base["9.weight"]
print("changed entries vs base:", int((d != 0).sum()))
for u in (349, 322):
    print(u, d[:, u])
