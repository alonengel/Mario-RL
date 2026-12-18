import numpy as np
w = dict(np.load("base.npz"))
for k,v in w.items():
    print(k, v.shape, v.dtype, float(np.abs(v).mean()))
W9 = w["9.weight"]; b9 = w["9.bias"]
np.set_printoptions(precision=3, suppress=True, linewidth=200)
print("9.bias", b9)
print("W9 row norms", np.linalg.norm(W9, axis=1))
print("W9 row means", W9.mean(axis=1))
# correlation among action rows
Wc = W9 - W9.mean(axis=0, keepdims=True)
print("centered row norms", np.linalg.norm(Wc, axis=1))
C = np.corrcoef(W9)
print(C)
