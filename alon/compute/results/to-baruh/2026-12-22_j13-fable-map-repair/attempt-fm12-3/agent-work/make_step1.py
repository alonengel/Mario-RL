"""Step 1: 'rising Mario -> keep A held and keep moving right'.
Ten existing hidden units that fire almost only while Mario moves up get a positive weight to R+A (2) and R+A+B (4)."""
import numpy as np
w = dict(np.load("base.npz"))
RISE = {503: 0.9, 113: 0.9, 277: 0.9, 254: 0.6, 289: 0.6, 402: 0.45, 318: 0.45, 469: 0.225, 95: 0.225, 158: 0.225}
W8 = w["8.weight"].copy()
for u, k in RISE.items():
    W8[2, u] += np.float32(k)
    W8[4, u] += np.float32(k)
w["8.weight"] = W8.astype(np.float32)
np.savez("work/step1.npz", **w)
b = dict(np.load("base.npz"))
print("changed entries:", int((w["8.weight"] != b["8.weight"]).sum()), "max abs change", float(np.abs(w["8.weight"] - b["8.weight"]).max()))
for k in b:
    assert w[k].dtype == np.float32 and w[k].shape == b[k].shape
