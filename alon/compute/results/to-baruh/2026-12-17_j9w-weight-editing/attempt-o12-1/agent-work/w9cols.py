import numpy as np, sys
sys.path.insert(0, "work")
from common import *
np.set_printoptions(precision=3, suppress=True, linewidth=220)
w = dict(np.load("base.npz"))
W9 = w["9.weight"]
units = [int(u) for u in sys.argv[1].split(",")]
print("unit   mean   " + " ".join(f"{n:>6s}" for n in NAMES) + "   (raw W9[:,h]); b7")
for h in units:
    print(f"{h:4d} {W9[:, h].mean():6.3f}  " + " ".join(f"{v:6.3f}" for v in W9[:, h]) + f"   {w['7.bias'][h]:.3f}")
