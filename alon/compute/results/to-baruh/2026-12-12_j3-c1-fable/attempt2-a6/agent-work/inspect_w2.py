import numpy as np
np.set_printoptions(linewidth=200, precision=3, suppress=True)
w = dict(np.load("base.npz"))
W7 = w["7.weight"]; b7=w["7.bias"]; W9=w["9.weight"]
n = np.linalg.norm(W7,axis=1)
big = np.flatnonzero(n>2)
print("num big-norm units", big.size, "of 512")
d = W9[1]-W9[0]
print("hist of norms", np.histogram(n, bins=[0,0.5,0.7,1,2,4,8,12,16,30]))
for i in big:
    print(i, "norm %.2f b7 %.3f W9 %.3f %.3f diff %.3f" % (n[i], b7[i], W9[0,i], W9[1,i], d[i]))
small = np.flatnonzero(n<=2)
print("small units: b7 mean", b7[small].mean(), "W9 abs mean", np.abs(W9[:,small]).mean(), "diff abs mean", np.abs(d[small]).mean())
