import numpy as np
w = {k: v.copy() for k, v in dict(np.load("work/try6.npz")).items()}
w["8.weight"][3, 204] += np.float32(0.25)     # unit 204 (Mario at the far left of the screen, nothing else active) -> right+B
np.savez("work/trial1.npz", **w)
print(w["8.weight"][:, 204])
