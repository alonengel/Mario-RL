import numpy as np, sys
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = sys.argv[4] if len(sys.argv) > 4 else "002"
t = np.load(f"log/calls/{call}/trace.npz"); zf = np.load(f"work/feats_{call}.npz")
f = zf["f"].reshape(-1, 64, 7, 7); valid = zf["valid"]
x = t["x_before"]; ep = t["episode"]; q = t["q"]; dq = q[:, 1] - q[:, 0]; a = t["action"]; r = t["random"]; P = t["picture"]
G, B, K = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
z = (f[:, 37, 6, 6] + f[:, 37, 6, 5] + f[:, 37, 6, 4] + f[:, 40, 6, 5] + f[:, 40, 6, 4] + f[:, 40, 6, 3]
     + f[:, 43, 6, 5] + f[:, 43, 6, 4] + f[:, 43, 6, 3] - G * (f[:, 40, 6, 6] + f[:, 43, 6, 6]) + B)
u = np.maximum(z, 0)
m = valid & (u > 0.02)
print("firing frames", m.sum(), "x-hist(50):", {int(k): int(v) for k, v in zip(*np.unique(x[m] // 50 * 50, return_counts=True))})
off = m & ~(((x >= 1030) & (x <= 1150)) | ((x >= 1310) & (x <= 1440)))
print("off-target firing:", off.sum(), "max u", u[off].max() if off.any() else 0, "x:", np.unique(x[off] // 10 * 10)[:30])
def pit_left(p):
    sky = (p[75:83, :] == 137).all(axis=0); c = np.flatnonzero(sky); return int(c[0]) if c.size else -1
for name, lo, hi in (("pit1", 1000, 1140), ("pit2", 1290, 1430)):
    mm = np.flatnonzero(valid & (x >= lo) & (x <= hi)); pc = np.array([pit_left(P[i]) for i in mm])
    print(name, "u by pit col mean[min]: " + " | ".join(f"{c}:{u[mm][pc==c].mean():.1f}[{u[mm][pc==c].min():.1f}]" for c in range(26, 63) if (pc == c).any()))
new = dq + K * u
for e_ in (14, 25, 0, 9):
    k = np.flatnonzero(valid & (ep == e_) & (x >= 1040) & (x <= 1135))
    print(f" pit1 ep{e_:2d}: " + " ".join(f"{x[i]}/{dq[i]:+.1f}>{new[i]:+.1f}{'' if not r[i] else 'R'}" for i in k))
for e_ in (4, 9):
    k = np.flatnonzero(valid & (ep == e_) & (x >= 1320) & (x <= 1440))
    print(f" pit2 ep{e_:2d}: " + " ".join(f"{x[i]}/{dq[i]:+.1f}>{new[i]:+.1f}{'' if not r[i] else 'R'}" for i in k))
