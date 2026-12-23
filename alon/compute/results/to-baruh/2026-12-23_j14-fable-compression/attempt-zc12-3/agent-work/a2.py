import sys, numpy as np
sys.path.insert(0, "work")
from util import *
np.set_printoptions(linewidth=300, threshold=100000)
t = load(0)
m = np.flatnonzero(t["episode"] == 2)
for j in (5, 14, 16):
    i = m[j]
    print("row", i, "step", t["step"][i], "x", t["x_before"][i], "action", t["action"][i])
    p = t["picture"][i]
    print(p[50:80, 20:48])
