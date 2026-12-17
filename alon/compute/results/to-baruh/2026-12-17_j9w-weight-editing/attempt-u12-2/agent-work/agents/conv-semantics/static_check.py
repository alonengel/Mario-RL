"""Real-data check of scroll/static-sensitive ground-row features."""
import numpy as np
from common import load, ME

np.set_printoptions(precision=2, suppress=True, linewidth=220)
d = load()
F = d["feat"].astype(np.float32)
x, ep, sx = d["x_before"], d["episode"], d["sx"]
L = np.load(ME / "labels.npz")
ndiff = L["ndiff"]
cam = d["cam"]
idx = d["idx"]
camv = cam - cam[idx[:, 0]]
ex = d["exact"]
groups = {
    "fully static (camv=0, ndiff<=5)": ex & (camv == 0) & (ndiff <= 5),
    "cam static, things move (camv=0, ndiff>20)": ex & (camv == 0) & (ndiff > 20),
    "slow scroll (1<=camv<12)": ex & (camv >= 1) & (camv < 12),
    "scroll (camv>=12)": ex & (camv >= 12),
    "fast scroll (camv>=24)": ex & (camv >= 24),
}
for k, m in groups.items():
    print(f"{k}: n={m.sum()}  x-range of states: {np.percentile(x[m], [5, 50, 95]) if m.sum() else ''}")
cand = [2692, 781, 2694, 778, 2688, 1316, 2690, 2691, 2693, 777, 779, 780, 782, 783, 2007, 2005, 2006, 2299, 2300, 2301,
        2781, 1900, 1893, 1899, 1901, 330]
print("\nfeature: mean (p10,p90) per group")
for f in cand:
    c, r, col = f // 49, (f % 49) // 7, f % 7
    s = []
    for k, m in groups.items():
        v = F[m, f]
        s.append(f"{v.mean():4.2f}({np.percentile(v, 10):4.2f},{np.percentile(v, 90):4.2f})")
    print(f"  f{f:4d} ch{c:2d} r{r} c{col}: " + "  ".join(s))
# row-6 sums of the flat channels
for chs in ([54], [15], [54, 15], [54, 15, 40, 46, 26]):
    v = sum(F[:, c * 49 + 42: c * 49 + 49].sum(1) for c in chs)
    print(f"\nrow6 sum over channels {chs}:")
    for k, m in groups.items():
        print(f"   {k:45s} mean {v[m].mean():5.2f} p10 {np.percentile(v[m], 10):5.2f} p50 {np.percentile(v[m], 50):5.2f} p90 {np.percentile(v[m], 90):5.2f}")
