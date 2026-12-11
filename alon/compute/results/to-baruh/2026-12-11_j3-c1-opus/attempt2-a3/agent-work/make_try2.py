"""Step 2 = step 1 + dead hidden unit 76 as a 'pit just behind Mario' detector that vetoes jumping.
W = ReLU(S0 + S1 - 0.5), S_k = ch40(r6,c_k) + ch43(r6,c_k); active from the pit's far edge to ~55 px after it.
Q0 += 1.5*W, Q1 -= 1.5*W.  Unit 76: pre-activation -0.18 +- 0.05 on all recorded states, so bias += 0.18."""
import numpy as np
w = dict(np.load("log/steps/01/network.npz"))
u = 76
idx = lambda c, r, k: c * 49 + r * 7 + k
for c in (40, 43):
    for k in (0, 1):
        w["7.weight"][u, idx(c, 6, k)] += np.float32(1.0)
w["7.bias"][u] += np.float32(0.18 - 0.5)
w["9.weight"][0, u] += np.float32(1.5)
w["9.weight"][1, u] += np.float32(-1.5)
assert all(v.dtype == np.float32 for v in w.values())
np.savez("work/try2.npz", **w)
print("saved work/try2.npz; b7[76] =", w["7.bias"][u], "W9[:,76] =", w["9.weight"][:, u])
