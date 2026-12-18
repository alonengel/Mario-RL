import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
w = dict(np.load("base.npz"))
for k, v in w.items():
    print(k, v.shape, v.dtype, float(np.abs(v).mean()), float(v.min()), float(v.max()))
W9, b9 = w["9.weight"], w["9.bias"]
print("9.bias", b9)
print("row norms W9", np.linalg.norm(W9, axis=1))
# correlation among action rows
c = np.corrcoef(W9)
print("corr of W9 rows\n", c)
# mean over actions removed
W9c = W9 - W9.mean(0, keepdims=True)
print("norm of action-centered rows", np.linalg.norm(W9c, axis=1))
print("norm of mean row", np.linalg.norm(W9.mean(0)))
b7 = w["7.bias"]
print("7.bias stats", b7.mean(), b7.std(), b7.min(), b7.max())
W7 = w["7.weight"]
print("W7 row norms: min/mean/max", np.linalg.norm(W7, axis=1).min(), np.linalg.norm(W7, axis=1).mean(), np.linalg.norm(W7, axis=1).max())
