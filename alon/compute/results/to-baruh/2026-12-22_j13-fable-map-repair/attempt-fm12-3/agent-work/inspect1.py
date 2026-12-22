import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
w = dict(np.load("base.npz"))
W6, b6, W8, b8 = w["6.weight"], w["6.bias"], w["8.weight"], w["8.bias"]
n6 = np.linalg.norm(W6, axis=1)
n8 = np.linalg.norm(W8, axis=0)
order = np.argsort(n6)
print("sorted W6 row norms:")
print(n6[order])
print("number with norm<1:", (n6 < 1).sum(), " >=1:", (n6 >= 1).sum())
small = n6 < 1
print("small-norm units: W8 col norm pct", np.percentile(n8[small], [0, 25, 50, 75, 100]))
print("large-norm units: W8 col norm pct", np.percentile(n8[~small], [0, 25, 50, 75, 100]))
print("small-norm units: bias pct", np.percentile(b6[small], [0, 25, 50, 75, 100]))
print("large-norm units: bias pct", np.percentile(b6[~small], [0, 25, 50, 75, 100]))
# W6 weight abs stats per channel
A = np.abs(W6[~small]).reshape((~small).sum(), 64, 7, 8)
print("mean abs W6 (alive units) per conv3 channel:")
print(A.mean(axis=(0, 2, 3)))
print("mean abs W6 (alive units) per location:")
print(A.mean(axis=(0, 1)))
