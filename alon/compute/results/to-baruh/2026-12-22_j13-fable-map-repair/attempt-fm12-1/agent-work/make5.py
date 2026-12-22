import numpy as np
w0 = dict(np.load("base.npz"))
w = {k: v.copy() for k, v in dict(np.load("work/try4.npz")).items()}
A = [2, 4, 5, 7, 9]                      # the five actions that hold A
for a in A:
    w["8.weight"][a, 37] -= np.float32(0.2)     # unit 37: "one cell above the ground, falling"
    w["8.weight"][a, 178] -= np.float32(0.1)    # unit 178: falling / landing just in front of an enemy
np.savez("work/try5.npz", **w)
print("changed entries vs base:", {k: int((w[k]!=w0[k]).sum()) for k in w0 if (w[k]!=w0[k]).any()})
