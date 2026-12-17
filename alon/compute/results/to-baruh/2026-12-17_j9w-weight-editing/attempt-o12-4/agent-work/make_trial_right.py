import numpy as np
w = dict(np.load("work/step1.npz"))
w["9.bias"][[1, 2, 3, 4]] += np.float32(1.0)
assert all(v.dtype == np.float32 for v in w.values())
np.savez("work/trial_right1.npz", **w)
print(w["9.bias"])
