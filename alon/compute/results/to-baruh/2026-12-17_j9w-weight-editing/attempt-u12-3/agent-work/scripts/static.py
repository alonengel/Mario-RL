import numpy as np, sys
np.set_printoptions(precision=4, suppress=True, linewidth=160)
w = dict(np.load(sys.argv[1]))
for k, v in w.items():
    print(k, v.shape, v.dtype, "mean|.|=%.4f" % np.abs(v).mean())
names = ["noop","R","R+A","R+B","R+A+B","A","L","L+A","L+B","L+A+B","down","up"]
b9 = w["9.bias"]; W9 = w["9.weight"]; W7 = w["7.weight"]; b7 = w["7.bias"]
print("\n9.bias:")
for a in range(12):
    print(f"  {a:2d} {names[a]:6s} {b9[a]: .4f}  rowmean={W9[a].mean(): .4f} rownorm={np.linalg.norm(W9[a]):.3f}")
spread = W9.max(0) - W9.min(0)
print("\nW9 spread per hidden unit (max-min across actions): mean %.4f, max %.4f" % (spread.mean(), spread.max()))
print("7.bias: mean %.4f std %.4f min %.4f max %.4f, #neg %d" % (b7.mean(), b7.std(), b7.min(), b7.max(), (b7 < 0).sum()))
n7 = np.linalg.norm(W7, axis=1)
print("7.weight row norms: mean %.4f min %.4f max %.4f" % (n7.mean(), n7.min(), n7.max()))
fav = W9.argmax(0); unfav = W9.argmin(0)
print("\n#hidden units whose largest output weight goes to action a:", np.bincount(fav, minlength=12))
print("#hidden units whose smallest output weight goes to action a:", np.bincount(unfav, minlength=12))
C = np.corrcoef(W9)
print("\ncorrelation of W9 rows:")
print("       " + " ".join(f"{n:>6s}" for n in names))
for a in range(12):
    print(f"{names[a]:6s} " + " ".join(f"{C[a, b]:6.2f}" for b in range(12)))
