import numpy as np
w = dict(np.load("base.npz"))
W9 = w["9.weight"].copy()
S = [137, 322, 349, 367, 379, 432, 463]
for u in S:
    W9[:, u] = W9[:, u].mean()          # same weight to every action: the unit keeps its value, loses its action preference
w["9.weight"] = W9.astype(np.float32)
np.savez("work/try1a.npz", **w)
