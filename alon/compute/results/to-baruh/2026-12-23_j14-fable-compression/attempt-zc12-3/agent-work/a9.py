import sys, numpy as np
sys.path.insert(0, "work")
from util import *
call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
eps = [int(a) for a in sys.argv[2:]] or [2, 12]
t = load(call); S = np.load(f"work/S{call}.npy"); M = np.load(f"work/M{call}.npy"); E = np.load(f"work/E{call}.npy")
code = t["hidden"][:, :32]
ep = t["episode"]; same = np.r_[False, ep[1:] == ep[:-1]]
row = M[:, 0]; h = 67 - row
vy = np.r_[0, row[1:] - row[:-1]]; vy[~same] = 0
dims = [14, 17, 13, 1, 30, 31, 19, 25, 3, 10, 0, 22, 26, 21, 11]
f = code[:, 14] + code[:, 17] - code[:, 19] - code[:, 25]
np.set_printoptions(linewidth=250, precision=1, suppress=True, threshold=1000000)
for e in eps:
    m = np.flatnonzero(ep == e)[:130]
    print("episode", e, " step x act rnd h vy | f |", dims)
    print(np.c_[t["step"][m], t["x_before"][m], t["action"][m], t["random"][m], h[m], vy[m], f[m], code[m][:, dims]])
