import numpy as np
w = dict(np.load("base.npz"))
W9 = w["9.weight"]
A2, K, c = 0.4, 0.45, 0.35
for a in (1, 2, 3, 4):
    W9[a, 367] += np.float32(A2)
W9[2, 463] += np.float32(K)
W9[2, 349] -= np.float32(K * c)
assert W9.dtype == np.float32
np.savez("work/try2.npz", **w)
b = dict(np.load("base.npz"))
for k in w:
    d = np.flatnonzero(w[k].ravel() != b[k].ravel())
    if d.size: print(k, "changed", d.size, [(int(i)//512, int(i)%512, round(float(b[k].ravel()[i]),4), round(float(w[k].ravel()[i]),4)) for i in d])
