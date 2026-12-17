import numpy as np
w = dict(np.load("work/step4.npz"))
w["9.bias"][2] -= np.float32(0.5)
assert all(v.dtype == np.float32 for v in w.values())
np.savez("work/step5.npz", **w)
print(np.round(w["9.bias"], 4))
