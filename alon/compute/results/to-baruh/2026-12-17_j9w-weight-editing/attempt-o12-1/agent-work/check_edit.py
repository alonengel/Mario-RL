import numpy as np, sys
b = dict(np.load("base.npz")); w = dict(np.load(sys.argv[1]))
for k in b:
    assert w[k].dtype == np.float32 and w[k].shape == b[k].shape, k
    d = w[k].astype(np.float64) - b[k]
    if np.any(d != 0):
        idx = np.argwhere(d != 0)
        print(k, "changed", len(idx), "l2", float(np.sqrt((d ** 2).sum())), "max|d|", float(np.abs(d).max()))
