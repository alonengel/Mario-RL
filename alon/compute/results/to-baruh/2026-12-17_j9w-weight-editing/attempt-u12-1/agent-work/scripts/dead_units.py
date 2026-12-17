import numpy as np
w = dict(np.load("base.npz"))
n = np.linalg.norm(w["7.weight"], axis=1)
d = np.flatnonzero(n < 2)
print(len(d), "dead units; first 40:", d[:40].tolist())
