import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
w = dict(np.load("base.npz"))
names = ["noop","R","R+A","R+B","R+A+B","A","L","L+A","L+B","L+A+B","down","up"]
W9, W7, b7 = w["9.weight"], w["7.weight"], w["7.bias"]
n7 = np.linalg.norm(W7, axis=1)
print("histogram of W7 row norms:", np.histogram(n7, bins=[0, 0.6, 0.65, 0.7, 0.8, 1, 2, 4, 8, 16]))
big = np.argsort(-n7)[:40]
print("unit  |W7|   b7     W9 col (actions 0..11)")
for u in big:
    print(f"{u:4d} {n7[u]:6.2f} {b7[u]: .3f} ", W9[:, u])
# W9 column norm vs W7 row norm
cn = np.linalg.norm(W9, axis=0)
print("corr(|W7 row|, |W9 col|) =", np.corrcoef(n7, cn)[0, 1])
print("# units with |W7|>1:", (n7 > 1).sum(), " >2:", (n7 > 2).sum())
