import numpy as np, sys
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = sys.argv[3] if len(sys.argv) > 3 else "002"
t = np.load(f"log/calls/{call}/trace.npz"); zf = np.load(f"work/feats_{call}.npz")
f = zf["f"].reshape(-1, 64, 7, 7); valid = zf["valid"]
x = t["x_before"]; ep = t["episode"]; q = t["q"]; dq = q[:, 1] - q[:, 0]; a = t["action"]; r = t["random"]
B, K = float(sys.argv[1]), float(sys.argv[2])
z = f[:, 22, 5, 5] + f[:, 60, 5, 5] + 0.5 * f[:, 22, 5, 4] + 0.5 * f[:, 7, 5, 3] + f[:, 62, 4, 4] + B
u = np.maximum(z, 0)
m = valid & (u > 0.02)
print("firing frames", m.sum(), "x-hist(100):", {int(k): int(v) for k, v in zip(*np.unique(x[m] // 100 * 100, return_counts=True))})
off = m & (x > 960) & (x < 2540)
print("firing for x in (960, 2540):", off.sum(), "max u", u[off].max() if off.any() else 0, "x:", np.unique(x[off] // 10 * 10)[:40])
if call == "002":
    pc = np.load("work/pipecol_002.npy")
    for name, lo, hi in (("pipe2", 480, 600), ("pipe3", 610, 730), ("pipe4", 790, 905)):
        mm = valid & (x >= lo) & (x <= hi) & (pc >= 0)
        print(name, "u by pipe col mean[min]: " + " | ".join(f"{c}:{u[mm & (pc == c)].mean():.1f}[{u[mm & (pc == c)].min():.1f}]" for c in range(44, 66) if (mm & (pc == c)).any()))
    new = dq + K * u
    for e_ in (9, 14, 12, 16, 1):
        k = np.flatnonzero(valid & (ep == e_) & (x >= 520) & (x <= 594))[:14]
        print(f" pipe2 ep{e_:2d}: " + " ".join(f"{x[i]}/{dq[i]:+.1f}>{new[i]:+.1f}{'' if not r[i] else 'R'}" for i in k))
    for e_ in (6, 9, 1, 27):
        k = np.flatnonzero(valid & (ep == e_) & (x >= 650) & (x <= 722))[:14]
        print(f" pipe3 ep{e_:2d}: " + " ".join(f"{x[i]}/{dq[i]:+.1f}>{new[i]:+.1f}{'' if not r[i] else 'R'}" for i in k))
