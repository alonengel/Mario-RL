"""Step-2 candidate = step 1 (work/try1.npz) + three narrow thresholded-copy units in dead units 7, 1, 2, 10.

T1 (pipe zone, unit 7):  h7  = relu(pre367 - 6)    -> R+A  +0.35   blocked at a tall pipe: push right holding A, keep A in
                                                                 the standing jump, turn back instead of walking left
T2 (pit 2,   unit 1):    h1  = relu(pre189 - 20)   -> R+B  +0.5    outer pit-2 run-up: run without hopping / re-pressing A
T3 (pit edges, unit 2):  h2  = relu(pre37 - 16.5)  -> L, L+A, L+B, L+A+B  -1.0   no left steering at the pit edges
T4 (first Goomba, u 10): h10 = relu(pre139 - 12)   -> R+B  +2.0    release A at the landing after a high early hop
"""
import numpy as np

w = {k: v.copy() for k, v in np.load("work/try1.npz").items()}


def copy_unit(dst, src, threshold, pushes):
    w["7.weight"][dst, :] = w["7.weight"][src, :]
    w["7.bias"][dst] = w["7.bias"][src] - np.float32(threshold)
    w["9.weight"][:, dst] = 0.0
    for a, v in pushes.items():
        w["9.weight"][a, dst] = np.float32(v)


copy_unit(7, 367, 6.0, {2: 0.35})
copy_unit(1, 189, 20.0, {3: 0.5})
copy_unit(2, 37, 16.5, {6: -1.0, 7: -1.0, 8: -1.0, 9: -1.0})
copy_unit(10, 139, 12.0, {3: 2.0})
for k, v in w.items():
    assert v.dtype == np.float32, k
np.savez("work/try2.npz", **w)

# verify against the analysts' candidate files (each built on try1)
t1 = dict(np.load("work/try1.npz"))
files = {"E1t6_35": "work/analysis/pipezone/cand_E1t6_35.npz", "p2both": "work/analysis/pits/cand_p2both.npz",
         "L139a": "work/analysis/g1/cand_L139a.npz"}
for name, f in files.items():
    c = dict(np.load(f))
    for k in t1:
        idx = np.flatnonzero(c[k].ravel() != t1[k].ravel())
        if idx.size:
            print(f"{name} {k}: {idx.size} entries differ from try1; identical in try2: "
                  f"{np.array_equal(c[k].ravel()[idx], w[k].ravel()[idx])}")
b = dict(np.load("base.npz"))
print("protected arrays identical to base:", all(np.array_equal(w[k], b[k]) for k in b if k[0] in "024"))
print("entries changed vs base:", {k: int((w[k] != b[k]).sum()) for k in b if (w[k] != b[k]).any()})
