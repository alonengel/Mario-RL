import sys, numpy as np
sys.path.insert(0, "work")
from util import *
np.set_printoptions(linewidth=260, suppress=True, precision=1)
t = load_trace(0)
loc = np.load("work/loc000.npy")
ep, x, st, act, rnd = t["episode"], t["x_before"], t["step"], t["action"], t["random"]
m = np.flatnonzero(ep == 20)
print("ep20: step x action random feetrow col score")
for i in m[100:]:
    print(st[i], x[i], act[i], int(rnd[i]), loc[i, 0], loc[i, 1], round(float(loc[i, 2]), 1))
