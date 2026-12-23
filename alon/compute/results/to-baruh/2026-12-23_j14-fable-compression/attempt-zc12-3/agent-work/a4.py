import sys, numpy as np
sys.path.insert(0, "work")
from util import *
from track import *
t = load(0); S = np.load("work/S0.npy"); P = np.load("work/P0.npy")
m = np.flatnonzero(t["episode"] == 2)
imgs = []
for j in range(24, 64, 1):
    i = m[j]
    p = t["picture"][i].astype(np.float32)
    d = np.abs(p - bg_for(P, S[i])); d[:11] = 0
    imgs.append(t["picture"][i]); imgs.append(np.clip(d * 6, 0, 255).astype(np.uint8))
save_png("work/fg0.png", montage(imgs, 10, k=2))
# print the diff values around Mario for a ground frame
np.set_printoptions(linewidth=250, threshold=100000)
for j in (26, 44, 47):
    i = m[j]
    p = t["picture"][i].astype(np.float32)
    d = (p - bg_for(P, S[i]))
    mc = int((t["x_before"][i] - S[i]) / SC)
    print("step", t["step"][i], "x", t["x_before"][i], "S", S[i], "expected col", mc)
    print(np.round(d[60:76, max(mc - 6, 0): mc + 14]).astype(int))
