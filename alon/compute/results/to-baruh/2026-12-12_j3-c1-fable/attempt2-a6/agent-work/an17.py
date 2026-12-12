import numpy as np, sys
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = sys.argv[4] if len(sys.argv) > 4 else "000"
t = np.load(f"log/calls/{call}/trace.npz"); zf = np.load(f"work/feats_{call}.npz")
f = zf["f"].reshape(-1, 64, 7, 7); valid = zf["valid"]
x = t["x_before"]; ep = t["episode"]; q = t["q"]; dq = q[:,1]-q[:,0]; a = t["action"]
G, B, K = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
T = f[:, 40, 6, 6] + f[:, 43, 6, 6] + f[:, 40, 6, 5] + f[:, 43, 6, 5]
z0 = T - G * f[:, 37, 6, 6]
for b in (0.0, B):
    u = np.maximum(z0 + b, 0)
    m = valid & (u > 0.02) & ((x < 990) | ((x > 1110) & (x < 1270)) | (x > 1380))
    print(f"bias {b}: off-pit firing frames {m.sum()}, u mean {u[m].mean() if m.any() else 0:.2f} max {u[m].max() if m.any() else 0:.2f}",
          "x-hist", {int(k): int(v) for k, v in zip(*np.unique(x[m] // 50 * 50, return_counts=True))})
u = np.maximum(z0 + B, 0); newdq = dq - K * u
def pit_left(p):
    sky = (p[75:83, :] == 137).all(axis=0); c = np.flatnonzero(sky); return int(c[0]) if c.size else -1
P = t["picture"]
for name, lo, hi in (("pit1", 960, 1104), ("pit2", 1230, 1376)):
    m = np.flatnonzero(valid & (x >= lo) & (x <= hi)); pc = np.array([pit_left(P[i]) for i in m])
    print(name, "u by pit col (mean/min/max):")
    print("   " + " | ".join(f"{c}: {u[m][pc==c].mean():.2f} {u[m][pc==c].min():.2f} {u[m][pc==c].max():.2f}" for c in range(52, 74) if (pc==c).any()))
for e_ in (15, 21, 23, 0, 9):
    m = np.flatnonzero(valid & (ep == e_) & (x >= 1027) & (x <= 1068))
    print(f" pit1 ep{e_:2d}: " + " ".join(f"{x[i]}/{dq[i]:+.1f}>{newdq[i]:+.1f}" for i in m))
for e_ in (3, 5, 15, 16, 21):
    m = np.flatnonzero(valid & (ep == e_) & (x >= 1310) & (x <= 1345))
    print(f" pit2 ep{e_:2d}: " + " ".join(f"{x[i]}/{dq[i]:+.1f}>{newdq[i]:+.1f}" for i in m))
