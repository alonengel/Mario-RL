"""Step 3 = step 2 + dead hidden unit 418 as a 'standing pressed against pipe 2, walk-animation peak' detector that
forces one release, breaking the A-held lock.  R = ReLU(5*ch8(r5,c4) - 5*ch7(r4,c3) - 3.25); dq -= 2*R.
Unit 418: pre-activation -0.20 +- 0.05 on all recorded states (never active), so bias += 0.20."""
import numpy as np
w = dict(np.load("log/steps/02/network.npz"))
u = 418
idx = lambda c, r, k: c * 49 + r * 7 + k
w["7.weight"][u, idx(8, 5, 4)] += np.float32(5.0)
w["7.weight"][u, idx(7, 4, 3)] += np.float32(-5.0)
w["7.bias"][u] += np.float32(0.20 - 3.25)
w["9.weight"][0, u] += np.float32(1.0)
w["9.weight"][1, u] += np.float32(-1.0)
assert all(v.dtype == np.float32 for v in w.values())
np.savez("work/try3.npz", **w)
print("saved work/try3.npz; b7[418] =", w["7.bias"][u], "W9[:,418] =", w["9.weight"][:, u])
