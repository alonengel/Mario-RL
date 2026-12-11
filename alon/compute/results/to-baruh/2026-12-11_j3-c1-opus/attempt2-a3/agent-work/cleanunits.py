"""Rank alive hidden units by how cleanly they fire for 'goomba 10-40 px ahead, on ground' vs everything else."""
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
w = dict(np.load(ROOT / "base.npz")); d = (w["9.weight"][1] - w["9.weight"][0]).astype(float)
Hs, gs, hs, xs = [], [], [], []
for call in (1, 2, 3):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz")); p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz")); gp = dict(np.load(ROOT / "work" / f"goomba_{call:03d}.npz"))
    Hs.append(t["hidden"].astype(float)); gs.append(gp["gcol"]); hs.append(np.where(p["bottom"] >= 0, 72 - p["bottom"], 99)); xs.append(t["x_before"])
H = np.concatenate(Hs); gcol = np.concatenate(gs); h = np.concatenate(hs); x = np.concatenate(xs)
gd = np.where(gcol >= 0, (gcol - 44) / 0.328, 999)
target = (h <= 2) & (gd >= 10) & (gd < 40)
air = (h >= 5) & (h < 60)
rest = ~target & ~((gd >= 0) & (gd < 60))
alive = np.flatnonzero(H.max(0) > 0)
rows = []
for u in alive:
    ta, re, ai = H[target, u].mean(), np.percentile(H[rest, u], 95), H[air, u].mean()
    if ta < 0.15: continue
    rows.append((ta / (re + ai + 0.05), u, ta, re, ai))
rows.sort(reverse=True)
print("unit   d     | goomba10-40 gnd mean | rest p95 | air mean")
for s, u, ta, re, ai in rows[:10]:
    prof = " ".join(f"{H[(h <= 2) & (gd >= b) & (gd < b + 10), u].mean():.2f}" for b in range(0, 80, 10))
    print(f"u{u:3d} {d[u]:+.2f} | {ta:.2f} | {re:.2f} | {ai:.2f} | by g 0..70 (ground): {prof}")
