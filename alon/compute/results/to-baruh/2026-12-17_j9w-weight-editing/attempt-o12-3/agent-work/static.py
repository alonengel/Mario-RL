import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=160)
w = dict(np.load("<packet>/base.npz"))
for k, v in w.items():
    print(k, v.shape, v.dtype, "meanabs=%.4f" % np.abs(v).mean())
names = ["noop","R","R+A","R+B","R+A+B","A","L","L+A","L+B","L+A+B","down","up"]
b9 = w["9.bias"]; W9 = w["9.weight"]
print("\n9.bias:")
for i,n in enumerate(names):
    print(f"  {i:2d} {n:6s} {b9[i]: .4f}  |W9 row| L2={np.linalg.norm(W9[i]):.3f}  mean={W9[i].mean(): .4f}  sum={W9[i].sum(): .3f}")
C = np.corrcoef(W9)
print("\ncorr of W9 rows:")
print(C)
b7 = w["7.bias"]; W7 = w["7.weight"]
print("\n7.bias stats: min %.3f max %.3f mean %.3f, #neg %d" % (b7.min(), b7.max(), b7.mean(), (b7<0).sum()))
spread = W9.max(0) - W9.min(0)
print("W9 col spread: mean %.3f max %.3f" % (spread.mean(), spread.max()))
rown = np.linalg.norm(W7, axis=1)
print("W7 row norms: min %.3f mean %.3f max %.3f" % (rown.min(), rown.mean(), rown.max()))
W9c = W9 - W9.mean(0, keepdims=True)
print("centered W9 col norm: mean %.3f max %.3f" % (np.linalg.norm(W9c,axis=0).mean(), np.linalg.norm(W9c,axis=0).max()))
