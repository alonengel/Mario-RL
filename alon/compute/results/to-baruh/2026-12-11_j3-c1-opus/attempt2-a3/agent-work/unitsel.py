"""Selectivity of hidden units for a group of on-ground states vs all other on-ground states (baseline trace)."""
import sys
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
w = dict(np.load(ROOT / "base.npz"))
d = (w["9.weight"][1] - w["9.weight"][0]).astype(np.float64)
t = dict(np.load(ROOT / "log/calls/000/trace.npz"))
p = dict(np.load(ROOT / "work/pos_000.npz"))
H = t["hidden"].astype(np.float64); x = t["x_before"]
q = t["q"].astype(float); dq = q[:, 1] - q[:, 0]
h = np.where(p["bottom"] >= 0, 72 - p["bottom"], 99)
ground = h <= 3
x0, x1 = int(sys.argv[1]), int(sys.argv[2])
G = ground & (x >= x0) & (x <= x1)
O = ground & ~((x >= x0 - 40) & (x <= x1 + 60))
Air = (h > 5) & (h < 99)
print(f"group n={G.sum()} others n={O.sum()}  mean dq group {dq[G].mean():+.2f}")
mg, mo = H[G].mean(0), H[O].mean(0)
p95 = np.percentile(H[O], 95, axis=0)
frac_o = (H[O] > 0.5 * np.maximum(mg, 1e-6)).mean(0)
score = (mg - mo) / (H[O].std(0) + 0.1)
for u in np.argsort(-score)[:20]:
    print(f" u{u:3d} d={d[u]:+.2f} group mean {mg[u]:.2f} (min {H[G, u].min():.2f}) | others mean {mo[u]:.2f} p95 {p95[u]:.2f} frac>half {frac_o[u]:.2f} | air mean {H[Air, u].mean():.2f}")
