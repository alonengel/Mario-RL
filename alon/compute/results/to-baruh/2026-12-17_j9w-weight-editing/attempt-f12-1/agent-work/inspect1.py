import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
w = dict(np.load("base.npz"))
for k,v in w.items():
    print(k, v.shape, v.dtype, float(np.abs(v).mean()), float(v.min()), float(v.max()))
print("9.bias", w["9.bias"])
W9 = w["9.weight"]
print("W9 row norms", np.linalg.norm(W9,axis=1))
# correlation between action rows
C = np.corrcoef(W9)
print(C)
print("7.bias stats", np.percentile(w["7.bias"],[0,5,25,50,75,95,100]))
print("W7 row norms pct", np.percentile(np.linalg.norm(w["7.weight"],axis=1),[0,5,25,50,75,95,100]))
