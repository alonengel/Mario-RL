"""Step 1: repurpose dead hidden unit 59 as a 'pit visible but not yet close' detector that vetoes jumping.

Feature index of conv channel c at (row, col) = c*49 + row*7 + col.
S_k = ch40(r6,c_k) + ch43(r6,c_k)  (bottom feature row: gap-in-the-ground detectors)
U   = ReLU(S5 + S6 - 2*S4 - 0.5)   (pit at feature column 5/6 = 35..90 px ahead, but not at column 4 = close)
Q0 += 1.5*U, Q1 -= 1.5*U  ->  dq -= ~3*U
Unit 59 never activates on recorded states (pre-activation -0.20 +- 0.04); its old weights are kept and +0.2 is
added to the bias to cancel that offset.
"""
import numpy as np

w = dict(np.load("base.npz"))
u = 59
idx = lambda c, r, k: c * 49 + r * 7 + k
for c in (40, 43):
    w["7.weight"][u, idx(c, 6, 5)] += np.float32(1.0)
    w["7.weight"][u, idx(c, 6, 6)] += np.float32(1.0)
    w["7.weight"][u, idx(c, 6, 4)] += np.float32(-2.0)
w["7.bias"][u] += np.float32(0.2 - 0.5)
w["9.weight"][0, u] += np.float32(1.5)
w["9.weight"][1, u] += np.float32(-1.5)
for k in w:
    assert w[k].dtype == np.float32
np.savez("work/try1.npz", **w)
print("saved work/try1.npz", "b7[59] =", w["7.bias"][u], "W9[:,59] =", w["9.weight"][:, u])
