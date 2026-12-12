import numpy as np, sys
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = "001"
t = np.load(f"log/calls/{call}/trace.npz"); zf = np.load(f"work/feats_{call}.npz")
f = zf["f"].reshape(-1, 64, 7, 7); valid = zf["valid"]
x = t["x_before"]; ep = t["episode"]; q = t["q"]; dq = q[:,1]-q[:,0]; a = t["action"]
B, K = float(sys.argv[1]), float(sys.argv[2])
z = f[:, 40, 6, 0] + f[:, 43, 6, 0] + f[:, 40, 6, 1] + f[:, 43, 6, 1]
u = np.maximum(z + B, 0)
m = valid & (u > 0.02)
print("firing frames", m.sum(), "x-hist(50):", {int(k): int(v) for k, v in zip(*np.unique(x[m] // 50 * 50, return_counts=True))})
for lo, hi in ((0, 1100), (1250, 1380), (1520, 2440), (2560, 4000)):
    k = m & (x >= lo) & (x < hi)
    if k.any(): print(f"  off-target [{lo},{hi}): n {k.sum()} u mean {u[k].mean():.2f} max {u[k].max():.2f} base dq mean {dq[k].mean():+.2f}")
print("u by x (bins of 7) after pit 2, mean/min/max and dq:")
for lo in range(1397, 1510, 7):
    k = valid & (x >= lo) & (x < lo + 7)
    if k.any(): print(f"  x {lo}-{lo+6}: n {k.sum():3d} u {u[k].mean():.2f} [{u[k].min():.2f},{u[k].max():.2f}] dq mean {dq[k].mean():+.2f} max {dq[k].max():+.2f}")
print("u by x after pit 1:")
for lo in range(1110, 1215, 7):
    k = valid & (x >= lo) & (x < lo + 7)
    if k.any(): print(f"  x {lo}-{lo+6}: n {k.sum():3d} u {u[k].mean():.2f} [{u[k].min():.2f},{u[k].max():.2f}] dq mean {dq[k].mean():+.2f} jumpfrac {np.mean(dq[k]>0):.2f}")
newdq = dq - K * u
for e_ in (3, 21, 23, 6, 9, 0, 5, 10, 27):
    k = np.flatnonzero(valid & (ep == e_) & (x >= 1425) & (x <= 1500))
    print(f" ep{e_:2d}: " + " ".join(f"{x[i]}/{dq[i]:+.1f}>{newdq[i]:+.1f}" for i in k))
