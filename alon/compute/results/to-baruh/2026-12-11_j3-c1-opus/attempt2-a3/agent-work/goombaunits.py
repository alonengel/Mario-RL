import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
w = dict(np.load(ROOT / "base.npz")); d = (w["9.weight"][1] - w["9.weight"][0]).astype(float)
Hs, gs, hs, xs, dqs = [], [], [], [], []
for call in (0, 1):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz"))
    p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz"))
    gp = dict(np.load(ROOT / "work" / f"goomba_{call:03d}.npz"))
    Hs.append(t["hidden"].astype(float)); gs.append(gp["gcol"]); hs.append(np.where(p["bottom"] >= 0, 72 - p["bottom"], 99)); xs.append(t["x_before"])
    q = t["q"].astype(float); dqs.append(q[:, 1] - q[:, 0])
H = np.concatenate(Hs); gcol = np.concatenate(gs); h = np.concatenate(hs); x = np.concatenate(xs); dq = np.concatenate(dqs)
gd = np.where(gcol >= 0, (gcol - 44) / 0.328, 999)
nearpit = np.zeros(len(x), bool)
for p0, p1 in [(1104, 1136), (1376, 1424)]:
    nearpit |= (x > p0 - 130) & (x < p1 + 20)
gnd = (h <= 3) & ~nearpit
for lo, hi in [(10, 30), (30, 50), (50, 80)]:
    G = gnd & (gd >= lo) & (gd < hi); O = gnd & (gd > 150)
    print(f"\non-ground, goomba {lo}-{hi} px (n={G.sum()}, mean dq {dq[G].mean():+.2f}) vs none (n={O.sum()}, mean dq {dq[O].mean():+.2f})")
    sc = (H[G].mean(0) - H[O].mean(0)) / (H[O].std(0) + 0.2)
    for u in np.argsort(-sc)[:8]:
        print(f"  u{u:3d} d={d[u]:+.2f}  goomba mean {H[G, u].mean():.2f}  none mean {H[O, u].mean():.2f} (p95 {np.percentile(H[O, u], 95):.2f})  score {sc[u]:.2f}")
