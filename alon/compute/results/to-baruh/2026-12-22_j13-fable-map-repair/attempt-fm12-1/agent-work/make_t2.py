import numpy as np
w = {k: v.copy() for k, v in dict(np.load("work/trial1.npz")).items()}
w["8.weight"][4, 487] += np.float32(0.045)     # unit 487 high (boxed-in Mario, e.g. the valley between the stairs) -> right+A+B
np.savez("work/trial2.npz", **w)
w0 = dict(np.load("base.npz"))
print("changed entries vs base:", int((w["8.weight"]!=w0["8.weight"]).sum()), " W8[:,487] =", np.round(w["8.weight"][:, 487],3))
