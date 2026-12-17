"""Step 4 candidate: step 3 + 1.0 on R, R+A, R+B, R+A+B (right actions vs NOOP and A)."""
import numpy as np

w = dict(np.load("work/step3.npz"))
w["9.bias"][[1, 2, 3, 4]] += np.float32(1.0)
assert all(v.dtype == np.float32 for v in w.values())
np.savez("work/step4.npz", **w)
print("9.bias:", np.round(w["9.bias"], 4))
for c in ["003", "004"]:
    Fe = np.load("work/feats_" + c + ".npy")
    H = np.maximum(Fe @ w["7.weight"].T + w["7.bias"], 0)
    q = H @ w["9.weight"].T + w["9.bias"]
    stuck = H[:, 177] > 2
    print("call %s: stuck->R+A+B %.1f%%" % (c, np.mean(q[stuck].argmax(1) == 4) * 100))
