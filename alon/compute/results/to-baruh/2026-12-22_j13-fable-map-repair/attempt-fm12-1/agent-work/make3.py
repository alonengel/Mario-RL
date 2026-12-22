import numpy as np
w0 = dict(np.load("base.npz"))
w = {k: v.copy() for k, v in w0.items()}
w["8.weight"][8, 438] = np.float32(-0.5)      # unit 438 no longer votes for left+B (braking); it now vetoes it
np.savez("work/try3.npz", **w)
print("changed:", {k: int((w[k]!=w0[k]).sum()) for k in w0 if (w[k]!=w0[k]).any()}, "old", float(w0["8.weight"][8,438]), "new", float(w["8.weight"][8,438]))
