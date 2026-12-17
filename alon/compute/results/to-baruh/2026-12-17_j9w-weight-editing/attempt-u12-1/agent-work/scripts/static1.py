import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)
w = dict(np.load("base.npz"))
names = ["noop","R","R+A","R+B","R+A+B","A","L","L+A","L+B","L+A+B","down","up"]
b9 = w["9.bias"]; W9 = w["9.weight"]; W7 = w["7.weight"]; b7 = w["7.bias"]
print("9.bias:")
for i,n in enumerate(names): print(f"  {i:2d} {n:6s} {b9[i]: .4f}   |W9 row| L2={np.linalg.norm(W9[i]):.3f} mean={W9[i].mean(): .4f}")
C = np.corrcoef(W9)
print("corr of W9 rows:\n", C)
Wc = W9 - W9.mean(0, keepdims=True)
print("row norms of W9 centred over actions:", np.linalg.norm(Wc, axis=1))
n7 = np.linalg.norm(W7, axis=1)
print("W7 row L2: min %.3f median %.3f max %.3f" % (n7.min(), np.median(n7), n7.max()))
print("b7: min %.3f median %.3f max %.3f, #neg %d" % (b7.min(), np.median(b7), b7.max(), (b7<0).sum()))
cn = np.linalg.norm(Wc, axis=0)
print("per-unit centred W9 col L2: min %.4f median %.4f max %.4f" % (cn.min(), np.median(cn), cn.max()))
order = np.argsort(-cn)[:20]
print("top20 units by centred W9 influence:", order, cn[order])
W7r = W7.reshape(512, 64, 7, 7)
sp = np.abs(W7r).sum(1)
print("mean |W7| spatial map over all units (rows top->bottom):\n", sp.mean(0))
