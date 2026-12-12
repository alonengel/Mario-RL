import numpy as np, sys
np.set_printoptions(linewidth=250, precision=2, suppress=True)
t = np.load("log/calls/000/trace.npz"); z = np.load("work/feats_000.npz")
f = z["f"].reshape(-1, 64, 7, 7); valid = z["valid"]
x = t["x_before"]; ep = t["episode"]; q = t["q"]; dq = q[:,1]-q[:,0]
u40 = f[:, 40, 6, 6] - f[:, 40, 6, 5]
u43 = f[:, 43, 6, 6] - f[:, 43, 6, 5]
u = np.maximum(u40, 0)
print("frames with u>0.05:", (u > 0.05).sum(), "of", valid.sum())
# where (x ranges) does it fire
xs = x[(u > 0.05) & valid]
print("x histogram of firing frames (bins of 50):")
h, e = np.histogram(xs, bins=np.arange(0, 2100, 50))
print({int(e[i]): int(h[i]) for i in range(len(h)) if h[i]})
# per-x profile near pit 1 and pit 2
for name, lo, hi in (("pit1", 990, 1060), ("pit2", 1270, 1345)):
    print(name)
    for xx in range(lo, hi):
        m = valid & (x == xx)
        if m.any():
            print(f"  x{xx} n{m.sum()} u40 {u40[m].mean():+.2f} [{u40[m].min():+.2f},{u40[m].max():+.2f}]  u43 {u43[m].mean():+.2f}  base dq {dq[m].mean():+.2f} [{dq[m].min():+.1f},{dq[m].max():+.1f}]")
