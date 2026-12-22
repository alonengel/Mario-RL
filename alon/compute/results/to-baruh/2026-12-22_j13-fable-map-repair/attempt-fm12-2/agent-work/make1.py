"""Step 1: unit 487 -> 'run right and jump' when the rest of the hidden layer is silent."""
import numpy as np

w = dict(np.load("base.npz"))
W8 = w["8.weight"]
u = 487
W8[4, u] += np.float32(0.30)   # right + A + B
W8[2, u] += np.float32(0.18)   # right + A
W8[3, u] += np.float32(0.18)   # right + B
W8[1, u] += np.float32(0.09)   # right
assert W8.dtype == np.float32
np.savez("work/try1.npz", **w)
print("new W8[:, 487] =", W8[:, u])
