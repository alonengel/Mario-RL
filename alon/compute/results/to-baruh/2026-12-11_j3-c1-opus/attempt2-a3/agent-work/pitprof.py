"""Profile chosen conv features vs distance to the next pit (all recorded states with a rebuilt stack)."""
import sys
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz"))
p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz"))
f = dict(np.load(ROOT / "work" / f"feat_{call:03d}.npz"))
F_, ok = f["feat"].reshape(-1, 64, 7, 7), f["ok"]
x = t["x_before"]
h = np.where(p["bottom"] >= 0, 72 - p["bottom"], 99)
pits = [(1104, 1136), (1376, 1424), (2448, 2480)]
def pit_dist(xx):
    ds = [p0 - xx for p0, p1 in pits if p0 - xx >= -40]
    return min(ds) if ds else 9999
dp = np.array([pit_dist(v) for v in x])
feats = [(40, 6, 4), (40, 6, 5), (40, 6, 6), (43, 6, 4), (43, 6, 5), (43, 6, 6), (40, 5, 6), (43, 5, 6)]
print("dp-bin   n(gnd) n(air) | " + " ".join(f"c{c}r{r}k{k}" for c, r, k in feats) + "   (ground means; air means in brackets for k6)")
for b0 in range(-35, 140, 7):
    m = ok & (dp >= b0) & (dp < b0 + 7)
    g = m & (h <= 3)
    a = m & (h > 3)
    if m.sum() == 0:
        continue
    vals = " ".join(f"{F_[g, c, r, k].mean() if g.sum() else float('nan'):8.2f}" for c, r, k in feats)
    print(f"{b0:4d}..{b0 + 6:4d} {g.sum():4d} {a.sum():4d} | {vals}   [{F_[a, 40, 6, 6].mean() if a.sum() else float('nan'):.2f} {F_[a, 43, 6, 6].mean() if a.sum() else float('nan'):.2f}]")
# what else activates them? states far from any pit
far_from = ok & (dp > 150)
for c, r, k in [(40, 6, 6), (43, 6, 6), (40, 6, 5), (43, 6, 5)]:
    v = F_[far_from, c, r, k]
    top = np.argsort(-v)[:5]
    rows_ = np.flatnonzero(far_from)[top]
    print(f"c{c}r{r}k{k} away from pits: mean {v.mean():.3f}, p99 {np.percentile(v, 99):.2f}, max {v.max():.2f} at x={list(x[rows_])} vals={np.round(v[top], 2)}")
