import sys, numpy as np
sys.path.insert(0, "work")
from util import *
from track import *
t = load(0)
S = cameras(t)
for it in range(3):
    P, cnt = build_pano(t, S)
    S2 = refine(t, S, P)
    print("iter", it, "mean |change|", np.abs(S2 - S).mean(), "max", np.abs(S2 - S).max())
    S = S2
P, cnt = build_pano(t, S)
np.save("work/S0.npy", S); np.save("work/P0.npy", P)
print("covered world columns:", (cnt > 0).sum(), "max", np.flatnonzero(cnt > 0).max())
# picture of the panorama, downsampled 3x horizontally, in two strips
Pd = np.nan_to_num(P[:, :1100], nan=0).reshape(84, -1)[:, ::3][:, :360]
save_png("work/pano0.png", up(Pd.astype(np.uint8), 4))
m = np.flatnonzero(t["episode"] == 2)
np.set_printoptions(linewidth=250, precision=1, suppress=True)
print(np.c_[t["step"][m], t["x_before"][m], S[m], t["x_before"][m] - S[m]][:70:3])
