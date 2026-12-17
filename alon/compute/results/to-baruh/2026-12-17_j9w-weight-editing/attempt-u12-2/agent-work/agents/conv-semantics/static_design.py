"""Distribution of ground-row (row 6) 'flat' channel sums vs camera scroll and scene, for a camera-static detector."""
import numpy as np
from common import load, ME

np.set_printoptions(precision=2, suppress=True, linewidth=220)
d = load()
F = d["feat"].astype(np.float32).reshape(-1, 64, 7, 7)
x, ep, cam, idx = d["x_before"], d["episode"], d["cam"], d["idx"]
camv = cam - cam[idx[:, 0]]
ex = d["exact"]
q = d["q"]


def S(chs, cols=range(7), row=6):
    return sum(F[:, c, row, list(cols)].sum(1) for c in chs)


cands = {
    "54+15 row6 c0-6": S([54, 15]),
    "54+15 row6 c1-6": S([54, 15], range(1, 7)),
    "54+15+40+46 row6 c1-6": S([54, 15, 40, 46], range(1, 7)),
    "54 row6 c1-6": S([54], range(1, 7)),
}
bins = [(0, 0), (1, 5), (6, 11), (12, 17), (18, 23), (24, 99)]
for name, s in cands.items():
    print(f"\n{name}: percentiles 5/25/50/75/95 by camera scroll over the stack (px, 3 decisions)")
    for a, b in bins:
        m = ex & (camv >= a) & (camv <= b)
        if m.sum():
            print(f"   camv {a:2d}-{b:2d}: n={m.sum():5d} " + " ".join(f"{v:5.1f}" for v in np.percentile(s[m], [5, 25, 50, 75, 95])))
    print("  camera-static states by x range:")
    for lo, hi in [(0, 200), (200, 450), (450, 600), (600, 640), (640, 700), (700, 760), (760, 860), (860, 1000), (1000, 3000)]:
        m = ex & (camv == 0) & (x >= lo) & (x < hi)
        if m.sum() >= 5:
            print(f"   x {lo:4d}-{hi:4d}: n={m.sum():5d} " + " ".join(f"{v:5.1f}" for v in np.percentile(s[m], [5, 25, 50, 75, 95])))
    print("  scrolling (camv>=12) states by x range:")
    for lo, hi in [(0, 200), (200, 450), (450, 600), (600, 700), (700, 800), (800, 1000), (1000, 1300), (1300, 3000)]:
        m = ex & (camv >= 12) & (x >= lo) & (x < hi)
        if m.sum() >= 5:
            print(f"   x {lo:4d}-{hi:4d}: n={m.sum():5d} " + " ".join(f"{v:5.1f}" for v in np.percentile(s[m], [5, 25, 50, 75, 95])))
