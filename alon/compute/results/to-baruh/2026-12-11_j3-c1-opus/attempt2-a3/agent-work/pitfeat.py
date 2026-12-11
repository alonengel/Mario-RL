"""Which conv channels/positions respond to a pit ahead? (statistics over recorded on-ground states)"""
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
t = dict(np.load(ROOT / "log/calls/000/trace.npz"))
p = dict(np.load(ROOT / "work/pos_000.npz"))
f = dict(np.load(ROOT / "work/feat_000.npz"))
F_, ok = f["feat"], f["ok"]
x = t["x_before"]
h = np.where(p["bottom"] >= 0, 72 - p["bottom"], 99)
ground = (h <= 3) & ok
pits = [(1104, 1136), (1376, 1424)]
def pit_dist(xx):
    ds = [p0 - xx for p0, p1 in pits if p0 - xx >= -20]
    return min(ds) if ds else 9999
dp = np.array([pit_dist(v) for v in x])
far = ground & (dp >= 55) & (dp <= 90)
near = ground & (dp >= 5) & (dp <= 50)
none = ground & (dp > 170) & (x > 150)
print("n far", far.sum(), "near", near.sum(), "none", none.sum())
M = lambda m: F_[m].reshape(-1, 64, 7, 7).mean(0)
Mf, Mn, M0 = M(far), M(near), M(none)
S0 = F_[none].reshape(-1, 64, 7, 7).std(0) + 0.05
np.set_printoptions(precision=2, suppress=True, linewidth=160)
diff = (Mf - M0) / S0
print("largest |far - none| (in std units of none), bottom rows 4-6:")
order = np.argsort(-np.abs(diff[:, 4:, :]).reshape(-1))[:25]
for k in order:
    c, rr, cc = np.unravel_index(k, (64, 3, 7)); rr += 4
    print(f" ch{c:2d} r{rr} c{cc}: far {Mf[c, rr, cc]:.2f} near {Mn[c, rr, cc]:.2f} none {M0[c, rr, cc]:.2f} (sd {S0[c, rr, cc]:.2f}) z={diff[c, rr, cc]:+.1f}")
