import numpy as np
w = dict(np.load("base.npz"))
for k,v in w.items():
    print(k, v.shape, v.dtype, float(np.abs(v).mean()))
np.set_printoptions(precision=3, suppress=True, linewidth=200)
print("9.bias", w["9.bias"])
W9 = w["9.weight"]
print("W9 row norms", np.linalg.norm(W9, axis=1))
print("W9 row means", W9.mean(axis=1))
# correlation between action rows
c = np.corrcoef(W9)
print(c)
print("7.bias stats", w["7.bias"].min(), w["7.bias"].max(), w["7.bias"].mean())
