import sys; sys.path.insert(0,"work")
from lib import *
w = dict(np.load("base.npz")); W1 = w["1.weight"]; b1 = w["1.bias"]
np.set_printoptions(linewidth=250, precision=2, suppress=True)
# energy per filter per (frame,class)
E = np.sqrt((W1**2).sum(axis=(2,3))).reshape(32,4,4)
print("per-filter L2 norm by class (rows: filters; cols: empty, solid, enemy, mario) for frame0..3")
for f in range(32):
    print(f"f{f:2d} b={b1[f]:+.2f} | " + " | ".join(" ".join(f"{E[f,k,c]:.2f}" for c in range(4)) for k in range(4)))
