import numpy as np
w = dict(np.load("base.npz"))
W9 = w["9.weight"]
A, K, c = 0.25, 0.45, 0.93
for a in (1, 3, 4):
    W9[a, 349] += np.float32(A)
W9[2, 349] += np.float32(A - K * c)
W9[2, 463] += np.float32(K)
assert W9.dtype == np.float32
np.savez("work/try1.npz", **w)
b = dict(np.load("base.npz"))
for k in w:
    d = np.flatnonzero(w[k].ravel() != b[k].ravel())
    if d.size: print(k, "changed", d.size, [(int(i)//512, int(i)%512, float(b[k].ravel()[i]), float(w[k].ravel()[i])) for i in d])
