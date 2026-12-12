import numpy as np
np.set_printoptions(linewidth=200, precision=3, suppress=True)
w = dict(np.load("base.npz"))
W7=w["7.weight"]; b7=w["7.bias"]; W9=w["9.weight"]
rn = np.linalg.norm(W7,axis=1)
print("num large-norm units", (rn>2).sum(), "small", (rn<=2).sum())
print(np.sort(rn))
d = W9[1]-W9[0]
big = np.where(rn>2)[0]
print("big units:", big.tolist())
for i in big:
    print(i, "norm %.2f bias %.3f w9 %.3f %.3f diff %.3f"%(rn[i], b7[i], W9[0,i], W9[1,i], d[i]))
small = np.where(rn<=2)[0]
print("small units: bias mean", b7[small].mean(), "abs diff mean", np.abs(d[small]).mean(), "max", np.abs(d[small]).max())
print("small W9 mean abs", np.abs(W9[:,small]).mean())
