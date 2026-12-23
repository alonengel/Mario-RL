import sys, numpy as np
sys.path.insert(0, "work")
from util import *
np.set_printoptions(linewidth=250, threshold=10**7)
t = load_trace(0)
m = np.flatnonzero(t["episode"] == 20)
p = t["picture"][m]; x = t["x_before"][m]
for i in (16, 17, 18, 19, 30, 31):
    print("frame", i, "x", x[i], "action", t["action"][m][i])
    print(p[i][60:76, 26:48])
