# Probe network: no knowledge of the code yet, so a code-independent policy.
# Q = 5.bias only: action 4 (right + A + B) always wins. Purpose: record codes + pictures for study.
import numpy as np
w = dict(np.load("base.npz"))
w["5.bias"] = w["5.bias"].copy()
w["5.bias"][4] = 1.0
np.savez("work/const4.npz", **w)
print({k: float(np.abs(v).sum()) for k, v in w.items() if k[0] != "0"})
