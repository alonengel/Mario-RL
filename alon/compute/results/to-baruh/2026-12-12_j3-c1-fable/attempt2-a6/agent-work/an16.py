import numpy as np, sys
np.set_printoptions(linewidth=250, precision=2, suppress=True)
t = np.load("log/calls/000/trace.npz"); zf = np.load("work/feats_000.npz")
f = zf["f"].reshape(-1, 64, 7, 7); valid = zf["valid"]
x = t["x_before"]; ep = t["episode"]; q = t["q"]; dq = q[:,1]-q[:,0]; a = t["action"]
h = np.load("work/h_000.npy")
G = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
B = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
K = float(sys.argv[3]) if len(sys.argv) > 3 else 6.0
z = f[:, 40, 6, 6] + f[:, 40, 6, 5] - G * f[:, 37, 6, 6] + B
u = np.maximum(z, 0)
print("G", G, "B", B, "K", K, " frames u>0.05:", ((u > 0.05) & valid).sum())
hist, e = np.histogram(x[(u > 0.05) & valid], bins=np.arange(0, 2100, 50))
print("x-hist of firing:", {int(e[i]): int(hist[i]) for i in range(len(hist)) if hist[i]})
for lo, hi in ((0, 990), (1110, 1270), (1380, 2100)):
    m = valid & (u > 0.05) & (x >= lo) & (x < hi)
    if m.any(): print(f"  off-pit [{lo},{hi}): n {m.sum()} u mean {u[m].mean():.2f} max {u[m].max():.2f}; base dq there mean {dq[m].mean():+.2f}; frac actions jump {a[m].mean():.2f}")
newdq = dq - K * u
print("pit1 approach, per episode: x/h/base dq -> new dq  (only x 1027..1062)")
for e_ in (15, 24, 21, 23, 4, 7, 1, 0, 9):
    m = np.flatnonzero(valid & (ep == e_) & (x >= 1027) & (x <= 1062))
    print(f" ep{e_:2d}: " + " ".join(f"{x[i]}/{h[i]}/{dq[i]:+.1f}>{newdq[i]:+.1f}" for i in m))
print("pit2 approach (x 1310..1345)")
for e_ in (3, 5, 15, 16, 21):
    m = np.flatnonzero(valid & (ep == e_) & (x >= 1310) & (x <= 1345))
    print(f" ep{e_:2d}: " + " ".join(f"{x[i]}/{dq[i]:+.1f}>{newdq[i]:+.1f}" for i in m))
