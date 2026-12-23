import sys, numpy as np
sys.path.insert(0, "work")
from util import *
t = load(1); S = np.load("work/S1.npy"); M = np.load("work/M1.npy")
x = t["x_before"]; ep = t["episode"]
np.set_printoptions(linewidth=250, precision=0, suppress=True)
print("x of Mario when the camera first reaches S>=20,40,60,80,100,120,142 per episode; then takeoff x of the first long jump; random actions with A in x 150..260")
rows = []
for e in range(30):
    m = np.flatnonzero(ep == e)
    r = [x[m][np.argmax(S[m] >= s)] if (S[m] >= s).any() else -1 for s in (20, 40, 60, 80, 100, 120, 142)]
    h = 67 - M[m, 0]
    rows.append(r)
    print(e, r, " start x", x[m][0])
rows = np.array(rows)
print("median", np.median(rows, 0), " min", rows.min(0), " max", rows.max(0))
