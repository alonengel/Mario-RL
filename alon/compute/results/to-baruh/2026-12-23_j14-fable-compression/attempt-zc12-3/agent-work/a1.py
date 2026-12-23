import sys, numpy as np
sys.path.insert(0, "work")
from util import *
np.set_printoptions(linewidth=250)
t = load(0)
m = np.flatnonzero(t["episode"] == 2)
for j in (0, 5, 12, 14, 16):
    i = m[j]
    print("row", i, "step", t["step"][i], "x", t["x_before"][i], "action", t["action"][i])
    p = t["picture"][i]
    print(p[40:84, 0:48])
# big zoom of a few frames
save_png("work/z1.png", montage([t["picture"][m[j]] for j in (0, 12, 14, 16, 30, 33)], 3, k=8))
