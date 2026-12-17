"""Units selective for 'on the ground right after the pit-1 landing' (x 1130-1200, on_ground, playing) versus
on-ground playing rows elsewhere (by x region). Ratio = mean in target / (max mean over other regions + 1).
Usage: python work/analysis/late/l23_ground_units.py"""
import numpy as np
from latelib import load, HERE

REG = [("start", 0, 200), ("G1", 200, 330), ("bricks", 330, 420), ("p1-p2", 420, 615), ("p2-p3", 615, 740),
       ("p3-p4", 740, 915), ("pit1 run", 915, 1110), ("TARGET", 1130, 1200), ("under", 1200, 1290), ("p2run", 1290, 1380),
       ("after", 1420, 2000)]
H, R = [], []
for call in (0, 1):
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    r = c["rows"]
    x = tr["x_before"][r]
    m = z["on_ground"][r].astype(bool) & (c["q"].max(1) >= 30)
    for j in np.flatnonzero(m):
        reg = next((n for n, a, b in REG if a <= x[j] < b), None)
        if reg:
            H.append(c["h"][j])
            R.append(reg)
H = np.array(H)
R = np.array(R)
names = [n for n, _, _ in REG]
print({n: int((R == n).sum()) for n in names})
means = np.array([H[R == n].mean(0) for n in names])
t = names.index("TARGET")
oth = [i for i in range(len(names)) if i != t]
ratio = means[t] / (means[oth].max(0) + 1)
for u in np.argsort(-ratio)[:12]:
    print(f"u{u:3d} ratio {ratio[u]:4.2f} | " + " ".join(f"{n}:{means[i, u]:.1f}" for i, n in enumerate(names)))
