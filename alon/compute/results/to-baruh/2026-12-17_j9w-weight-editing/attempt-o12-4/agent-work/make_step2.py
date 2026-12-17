"""Step 2 candidate: step 1 + right bias (+1 on R, R+A, R+B, R+A+B) + R+A+B -1  (net: +1 on R, R+A, R+B)."""
import sys
import numpy as np

alpha177 = float(sys.argv[1]) if len(sys.argv) > 1 else 0.6
w = dict(np.load("work/step1.npz"))
w["9.bias"][[1, 2, 3, 4]] += np.float32(1.0)
w["9.bias"][4] -= np.float32(1.0)
w["9.weight"][4, 177] = np.float32(alpha177)
assert all(v.dtype == np.float32 for v in w.values())
np.savez("work/step2.npz", **w)
print("9.bias:", np.round(w["9.bias"], 4), " W9[RAB,177] =", w["9.weight"][4, 177])

# offline check on all recorded states
for c in ["000", "001", "002"]:
    Fe = np.load("work/feats_" + c + ".npy")
    H = np.maximum(Fe @ w["7.weight"].T + w["7.bias"], 0)
    q = H @ w["9.weight"].T + w["9.bias"]
    stuck = H[:, 177] > 2
    print("call %s: stuck states (unit177>2) n=%d, choose R+A+B %.1f%%" % (c, stuck.sum(), np.mean(q[stuck].argmax(1) == 4) * 100))
