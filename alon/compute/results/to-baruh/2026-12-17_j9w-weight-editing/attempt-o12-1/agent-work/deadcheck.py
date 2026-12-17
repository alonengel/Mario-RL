import numpy as np, sys
sys.path.insert(0, "work")
from common import *

w = dict(np.load("base.npz"))
Hmax = np.zeros(512)
for call in ("000", "001", "002"):
    F = np.load(f"work/F_{call}.npy")
    Hmax = np.maximum(Hmax, head(w, F)[1].max(0))
u = int(sys.argv[1]) if len(sys.argv) > 1 else 0
print("unit", u, "max activation in all traces (base):", float(Hmax[u]))
print("W9[:, u] =", np.round(w["9.weight"][:, u], 3), " b7 =", float(w["7.bias"][u]))
print("never-active units:", int((Hmax == 0).sum()))
