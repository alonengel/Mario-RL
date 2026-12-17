import numpy as np
w = dict(np.load("base.npz"))
for k, v in w.items():
    print(k, v.shape, v.dtype, "mean|.|=%.4f" % np.abs(v).mean(), "min=%.4f max=%.4f" % (v.min(), v.max()))
b9 = w["9.bias"]; W9 = w["9.weight"]
print("9.bias:", np.round(b9, 4))
print("W9 row norms:", np.round(np.linalg.norm(W9, axis=1), 3))
print("W9 row sums:", np.round(W9.sum(axis=1), 3))
b7 = w["7.bias"]
print("7.bias stats: mean %.4f, #neg %d, #pos %d" % (b7.mean(), (b7<0).sum(), (b7>0).sum()))
W7 = w["7.weight"]
print("W7 row norms: min %.3f median %.3f max %.3f" % tuple(np.percentile(np.linalg.norm(W7, axis=1), [0,50,100])))
