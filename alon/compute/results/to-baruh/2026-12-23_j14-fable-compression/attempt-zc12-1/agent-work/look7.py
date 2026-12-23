import sys, numpy as np
sys.path.insert(0, "work")
from util import *
np.set_printoptions(linewidth=300, threshold=10**7)
t = load_trace(0)
m = np.flatnonzero(t["episode"] == 20)
st = t["step"][m]
for s in (232, 244):
    i = m[st == s][0]
    print("step", s, "x", t["x_before"][i])
    print(t["picture"][i][44:74, 36:66])
