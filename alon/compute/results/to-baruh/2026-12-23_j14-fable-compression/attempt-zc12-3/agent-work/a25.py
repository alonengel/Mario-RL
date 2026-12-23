import sys, numpy as np
sys.path.insert(0, "work")
from util import *
t0 = load(0); S0 = np.load("work/S0.npy"); t1 = load(1); S1 = np.load("work/S1.npy")
i0 = np.flatnonzero((S0 >= 20) & (S0 < 24))[0]
i1 = np.flatnonzero((S1 >= 788) & (S1 < 792))[0]
print("S0", S0[i0], "S1", S1[i1], "code distance", np.linalg.norm(t0["hidden"][i0, :32] - t1["hidden"][i1, :32]))
save_png("work/alias.png", montage([t0["picture"][i0], t1["picture"][i1]], 2, k=6))
