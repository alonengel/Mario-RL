import sys, numpy as np
sys.path.insert(0, "work")
from util import *
np.set_printoptions(precision=2, suppress=True, linewidth=220)
t = load(0)
for k, v in t.items(): print(k, v.shape, v.dtype)
n = len(t["episode"])
print("rows", n)
act = t["action"]; rnd = t["random"]
print("action counts (policy):", np.bincount(act[~rnd], minlength=12))
print("action counts (random):", np.bincount(act[rnd], minlength=12))
code = t["hidden"][:, :32]
print("code mean", code.mean(0)); print("code std", code.std(0))
# first rows of episode 2
m = t["episode"] == 2
print(np.c_[t["step"][m], t["x_before"][m], act[m], rnd[m]][:80])
# a montage of episode 2, every decision for first 60
imgs = [t["picture"][i] for i in np.flatnonzero(m)[:48]]
save_png("work/ep2_a.png", montage(imgs, 8, k=3))
