import numpy as np, sys
np.set_printoptions(precision=4, suppress=True, linewidth=160)
w = dict(np.load(sys.argv[1]))
for k, v in w.items():
    print(k, v.shape, v.dtype, "mean|.|=%.4f" % np.abs(v).mean())
W9, b9 = w["9.weight"], w["9.bias"]
W7, b7 = w["7.weight"], w["7.bias"]
names = ["noop","R","R+A","R+B","R+A+B","A","L","L+A","L+B","L+A+B","down","up"]
print("9.bias:")
for a in range(12):
    print(f"  {a:2d} {names[a]:6s} bias={b9[a]: .4f}  |W9 row| L2={np.linalg.norm(W9[a]):.3f} mean={W9[a].mean(): .4f} pos={np.sum(W9[a]>0)}")
C = np.corrcoef(W9)
print("corr between W9 rows:\n", C)
print("7.bias stats: min %.4f max %.4f mean %.4f, n>0: %d" % (b7.min(), b7.max(), b7.mean(), (b7>0).sum()))
rn = np.linalg.norm(W7, axis=1)
print("7.weight row norms: min %.3f med %.3f max %.3f" % (rn.min(), np.median(rn), rn.max()))
