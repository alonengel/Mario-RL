import sys

import numpy as np

t = np.load(sys.argv[1] + "/trace.npz")
p = t["picture"][:2000]
v, c = np.unique(p, return_counts=True)
o = np.argsort(-c)[:15]
print([(int(v[i]), int(c[i])) for i in o])
print("shape", t["picture"].shape, t["hidden"].shape, t["hidden"].dtype)
