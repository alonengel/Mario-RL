import numpy as np
w = dict(np.load("base.npz"))
for k, v in w.items():
    print(k, v.shape, v.dtype, float(np.abs(v).mean()))
b9 = w["9.bias"]; W9 = w["9.weight"]; b7 = w["7.bias"]; W7 = w["7.weight"]
names = ["noop","R","R+A","R+B","R+A+B","A","L","L+A","L+B","L+A+B","down","up"]
print("9.bias:", " ".join(f"{n}={x:.3f}" for n, x in zip(names, b9)))
print("W9 row norms:", " ".join(f"{n}={np.linalg.norm(r):.3f}" for n, r in zip(names, W9)))
print("W9 row means:", " ".join(f"{n}={r.mean():.4f}" for n, r in zip(names, W9)))
print("7.bias stats: mean", b7.mean(), "min", b7.min(), "max", b7.max(), "neg count", (b7<0).sum())
# correlation of W9 rows
C = np.corrcoef(W9)
np.set_printoptions(precision=2, suppress=True, linewidth=200)
print(C)
