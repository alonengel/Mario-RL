import numpy as np
w0 = dict(np.load("base.npz"))
w = {k: v.copy() for k, v in dict(np.load("work/try5.npz")).items()}
for a in [2, 4, 5, 7, 9]:
    w["8.weight"][a, 37] -= np.float32(0.15)       # total -0.35 on the A-actions for unit 37
np.savez("work/try6.npz", **w)
print("changed entries vs base:", {k: int((w[k]!=w0[k]).sum()) for k in w0 if (w[k]!=w0[k]).any()})
print("W8[A-actions,37] base:", w0["8.weight"][[2,4,5,7,9],37], "now:", w["8.weight"][[2,4,5,7,9],37])
