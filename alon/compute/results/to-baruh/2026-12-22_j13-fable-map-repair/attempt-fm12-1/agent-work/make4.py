import numpy as np
w0 = dict(np.load("base.npz"))
w = dict(np.load("work/try3.npz"))
w = {k: v.copy() for k, v in w.items()}
w["8.weight"][7, 289] -= np.float32(0.045)     # unit 289 (rising) speaks a little less for left+A
np.savez("work/try4.npz", **w)
for k in w0:
    idx = np.argwhere(w[k] != w0[k])
    for i in idx: print(k, tuple(int(v) for v in i), float(w0[k][tuple(i)]), "->", float(w[k][tuple(i)]))
