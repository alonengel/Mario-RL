"""Step-1 candidate: E1 (stuck units vote for R+A) + C1 (thresholded copy of unit 153 holds A in the tall-pipe run-up).

E1: 9.weight[2, 367] += 0.20
C1: dead unit 0 becomes relu(pre153 - 12):  7.weight[0,:] = 7.weight[153,:];  7.bias[0] = 7.bias[153] - 12
    and its output column only pushes R+A+B: 9.weight[:,0] = 0; 9.weight[4,0] = 0.35
"""
import numpy as np

w = {k: v.copy() for k, v in np.load("base.npz").items()}
# E1
w["9.weight"][2, 367] += np.float32(0.20)
# C1
w["7.weight"][0, :] = w["7.weight"][153, :]
w["7.bias"][0] = w["7.bias"][153] - np.float32(12.0)
w["9.weight"][:, 0] = 0.0
w["9.weight"][4, 0] = np.float32(0.35)
for k, v in w.items():
    assert v.dtype == np.float32, k
np.savez("work/try1.npz", **w)

# check against the analysts' single-edit candidate files
e1 = dict(np.load("work/analysis/stuck/cand_367ra20.npz"))
c1 = dict(np.load("work/analysis/pipes/cand_C1_thr153_T12_d035.npz"))
b = dict(np.load("base.npz"))
for name, cand in (("E1", e1), ("C1", c1)):
    for k in b:
        changed = np.flatnonzero(cand[k].ravel() != b[k].ravel())
        if changed.size:
            same = np.array_equal(cand[k].ravel()[changed], w[k].ravel()[changed])
            print(f"{name} {k}: {changed.size} entries changed in the analyst file; identical in try1: {same}")
d = {k: np.flatnonzero(w[k].ravel() != b[k].ravel()).size for k in b}
print("entries changed in try1:", {k: n for k, n in d.items() if n})
