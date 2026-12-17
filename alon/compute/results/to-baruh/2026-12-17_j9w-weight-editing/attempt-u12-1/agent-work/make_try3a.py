"""Trial 3a = step 2 (work/try2.npz) + "never steer left": 9.bias of L, L+A, L+B, L+A+B lowered by 5.0.
The largest lead of a left action over the best non-left action in all recorded decisions of calls 0-2 is 3.89,
so 5.0 removes every greedy left choice there (random actions still include left)."""
import numpy as np

w = {k: v.copy() for k, v in np.load("work/try2.npz").items()}
for a in (6, 7, 8, 9):
    w["9.bias"][a] -= np.float32(5.0)
assert all(v.dtype == np.float32 for v in w.values())
np.savez("work/try3a.npz", **w)
print("9.bias now:", w["9.bias"])
