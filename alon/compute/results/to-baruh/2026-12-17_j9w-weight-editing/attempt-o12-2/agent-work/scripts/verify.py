"""Check a logged step network against base: which arrays changed, and the exact changes.
python verify.py STEPDIR"""
import sys

import numpy as np

base = dict(np.load("base.npz"))
w = dict(np.load(f"{sys.argv[1]}/network.npz"))
for k in base:
    idx = np.flatnonzero(w[k].ravel() != base[k].ravel())
    if len(idx):
        print(k, "changed entries:", len(idx))
        for i in idx[:10]:
            print(f"   flat {i} (index {np.unravel_index(i, base[k].shape)}): {base[k].ravel()[i]:.6f} -> {w[k].ravel()[i]:.6f}")
    assert w[k].dtype == np.float32 and w[k].shape == base[k].shape
print("all other arrays identical to base")
