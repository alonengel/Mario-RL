"""Features that tell the wide pit (pit 2) from the narrow one (pit 1) when the near edge is at the same place.
python work/widegap.py CALL L0 L1"""
import sys
import numpy as np
call, l0, l1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
t = np.load(f"log/calls/{call}/trace.npz")
Fz = np.load(f"work/feat_{call}.npz")
valid = Fz["valid"]
F = Fz["feat"]
Z = np.load(f"work/pit_{call}.npz")
left, width = Z["left"], Z["right"] - Z["left"] + 1
xb = t["x_before"]
p1 = valid & (width >= 8) & (width <= 10) & (left >= l0) & (left <= l1) & (xb > 1000) & (xb < 1120)
p2 = valid & (width >= 13) & (width <= 15) & (left >= l0) & (left <= l1) & (xb > 1300) & (xb < 1400)
print("pit1 frames", p1.sum(), "pit2 frames", p2.sum())
on = F > 0.08
f1, f2 = on[p1].mean(0), on[p2].mean(0)
m2 = np.median(F[p2].astype(np.float32), axis=0)
q10 = np.quantile(F[p2].astype(np.float32), 0.1, axis=0)
mx1 = F[p1].astype(np.float32).max(0)
other = valid & ~((xb > 1280) & (xb < 1440))
fo = on[other].mean(0)
order = np.argsort(-(f2 - f1 - fo))[:16]
print("feature        pit2 frac / median / q10 | pit1 frac / max | active elsewhere (frac, where)")
for k in order:
    xs = xb[other & on[:, k]]
    where = np.unique(xs // 100 * 100, return_counts=True)
    print(f"ch{k // 49}[{k % 49 // 7},{k % 7}]".ljust(12) + f" {f2[k]:.2f} / {m2[k]:.2f} / {q10[k]:.2f} | {f1[k]:.2f} / {mx1[k]:.2f} | {fo[k]:.3f}  " + " ".join(f"{a}:{n}" for a, n in zip(*where)))
