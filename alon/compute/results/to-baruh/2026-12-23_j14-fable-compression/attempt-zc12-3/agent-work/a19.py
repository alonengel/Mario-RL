import sys, numpy as np
sys.path.insert(0, "work")
from util import *
t = load(1); S = np.load("work/S1.npy")
x = t["x_before"]; ep = t["episode"]
np.set_printoptions(linewidth=250)
print("row 60 of the picture, columns 30..60, for the last frame at x=898 of several episodes (pipe 4 is the bright/dark pattern)")
for e in (0, 1, 3, 4, 10, 11, 21, 28):
    m = np.flatnonzero((ep == e) & (x == 898))
    if len(m) == 0: continue
    i = m[-1]
    print(e, "S=%.1f" % S[i], t["picture"][i][60, 30:60].tolist())
code = t["hidden"][:, :32]
ref = None
for e in (0, 1, 3, 4, 10, 11, 21, 28):
    m = np.flatnonzero((ep == e) & (x == 898))
    if len(m) == 0: continue
    c = code[m[-1]]
    if ref is None: ref = c
    print(e, "code distance to episode 0's stuck frame: %.2f" % np.linalg.norm(c - ref))
