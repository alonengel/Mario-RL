import numpy as np, sys
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = "002"
t = np.load(f"log/calls/{call}/trace.npz"); zf = np.load(f"work/feats_{call}.npz")
f = zf["f"].reshape(-1, 64, 7, 7); valid = zf["valid"]
x = t["x_before"]; ep = t["episode"]; q = t["q"]; dq = q[:, 1] - q[:, 0]; a = t["action"]; r = t["random"]
G5, G4, B, K = [float(v) for v in sys.argv[1:5]]
z = f[:, 60, 5, 6] + f[:, 63, 6, 5] - G5 * f[:, 60, 5, 5] - G4 * f[:, 3, 4, 6] + B
u = np.maximum(z, 0)
m = valid & (u > 0.02)
print("firing frames", m.sum(), "x-hist(50):", {int(k): int(v) for k, v in zip(*np.unique(x[m] // 50 * 50, return_counts=True))})
pc = np.load("work/pipecol_002.npy")
for name, lo, hi in (("pipe2", 480, 600), ("pipe3", 610, 730), ("pipe4", 790, 905)):
    mm = valid & (x >= lo) & (x <= hi) & (pc >= 0)
    print(name, "u by pipe col mean[max]: " + " | ".join(f"{c}:{u[mm & (pc == c)].mean():.1f}[{u[mm & (pc == c)].max():.1f}]" for c in range(58, 78) if (mm & (pc == c)).any()))
off = m & ~((x >= 495) & (x <= 545))
print("firing outside x 495-545:", off.sum(), "max", u[off].max() if off.any() else 0, sorted(set((x[off] // 10 * 10).tolist()))[:30])
new = dq - K * u
for e_ in (9, 14, 18, 27, 12, 16, 1, 2, 13):
    k = np.flatnonzero(valid & (ep == e_) & (x >= 498) & (x <= 552))
    print(f" ep{e_:2d}: " + " ".join(f"{x[i]}/{dq[i]:+.1f}>{new[i]:+.1f}{'' if not r[i] else 'R'}" for i in k))
