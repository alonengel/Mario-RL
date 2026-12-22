import sys; sys.path.insert(0,"work")
import numpy as np, edits, sim
w0 = dict(np.load("base.npz"))
w = edits.e3_no_left(edits.e1_silent_default(w0, margin=0.3), delta=2.0)
for k in w0: assert w[k].dtype == np.float32 and w[k].shape == w0[k].shape
np.savez("work/try1.npz", **w)
for k in w0:
    d = (w[k] != w0[k]).sum()
    if d: print(k, "changed entries:", int(d), "max abs change:", float(np.abs(w[k]-w0[k]).max()))
sim.compare("000", w)
