import sys, numpy as np
sys.path.insert(0, "work")
from util import *
np.set_printoptions(linewidth=250, threshold=10**7)
t = load_trace(0)
m = np.flatnonzero(t["episode"] == 20)
p = t["picture"][m]
for i in (0, 4, 7, 12):
    print("frame", i, "x", t["x_before"][m][i])
    print(p[i][44:76, 0:24])
