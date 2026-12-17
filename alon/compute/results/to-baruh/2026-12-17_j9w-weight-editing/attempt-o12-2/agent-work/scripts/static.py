import numpy as np, sys
np.set_printoptions(precision=3, suppress=True, linewidth=160)
w = dict(np.load(sys.argv[1]))
for k, v in w.items():
    print(k, v.shape, v.dtype, "mean|.|=%.4f" % np.abs(v).mean())
A = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
b9 = w["9.bias"]; W9 = w["9.weight"]; W7 = w["7.weight"]; b7 = w["7.bias"]
print("\n9.bias:")
for a in range(12):
    print(f"  {a:2d} {A[a]:6s} bias={b9[a]: .3f}  |W9 row| L2={np.linalg.norm(W9[a]):.3f}  sum={W9[a].sum(): .3f}  pos={np.sum(W9[a] > 0)}")
print("\n7.bias stats: min %.3f max %.3f mean %.3f, #>0: %d" % (b7.min(), b7.max(), b7.mean(), (b7 > 0).sum()))
rn = np.linalg.norm(W7, axis=1)
print("7.weight row norms: min %.3f median %.3f max %.3f" % (rn.min(), np.median(rn), rn.max()))
cn = np.linalg.norm(W9, axis=0)
print("9.weight col norms: min %.4f median %.4f max %.4f; #col norm<0.05: %d" % (cn.min(), np.median(cn), cn.max(), (cn < 0.05).sum()))
C = np.corrcoef(W9)
print("\ncorr of W9 rows:")
print("      " + " ".join(f"{a:>6s}" for a in A))
for i in range(12):
    print(f"{A[i]:6s}" + " ".join(f"{C[i, j]:6.2f}" for j in range(12)))
