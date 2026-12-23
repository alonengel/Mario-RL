import sys, numpy as np
sys.path.insert(0, "work")
from util import *
from track import *
t = load(0); S = np.load("work/S0.npy"); P = np.load("work/P0.npy")
n = len(S)
M = np.zeros((n, 3))
for i in range(n):
    M[i] = find_mario(t["picture"][i], P, S[i], t["x_before"][i])
np.save("work/M0.npy", M)
np.set_printoptions(linewidth=250, precision=1, suppress=True)
for ep in (2, 0):
    m = np.flatnonzero(t["episode"] == ep)
    print("episode", ep, "cols: step x S action random row col score  col-(x-S)/SC")
    print(np.c_[t["step"][m], t["x_before"][m], S[m], t["action"][m], t["random"][m], M[m], M[m, 1] - (t["x_before"][m] - S[m]) / SC][:75])
