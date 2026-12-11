"""Which hidden units carry the network's own 'jump at a goomba 25-50 px ahead' response (on ground)?"""
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
w = dict(np.load(ROOT / "base.npz")); d = (w["9.weight"][1] - w["9.weight"][0]).astype(float)
Hs, gs, hs, xs, dqs = [], [], [], [], []
for call in (0, 1, 2):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz"))
    p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz")); gp = dict(np.load(ROOT / "work" / f"goomba_{call:03d}.npz"))
    Hs.append(t["hidden"].astype(float)); gs.append(gp["gcol"]); hs.append(np.where(p["bottom"] >= 0, 72 - p["bottom"], 99)); xs.append(t["x_before"])
    q = t["q"].astype(float); dqs.append(q[:, 1] - q[:, 0])
H = np.concatenate(Hs); gcol = np.concatenate(gs); h = np.concatenate(hs); x = np.concatenate(xs); dq = np.concatenate(dqs)
gd = np.where(gcol >= 0, (gcol - 44) / 0.328, 999)
nearpit = np.zeros(len(x), bool)
for p0, p1 in [(1104, 1136), (1376, 1424)]:
    nearpit |= (x > p0 - 130) & (x < p1 + 70)
gnd = (h <= 3) & ~nearpit
G = gnd & (gd >= 25) & (gd < 50); O = gnd & (gd > 150)
C = H * d
diff = C[G].mean(0) - C[O].mean(0)
print(f"goomba 25-50 on ground n={G.sum()} mean dq {dq[G].mean():+.2f} (median {np.median(dq[G]):+.2f}, frac<0 {np.mean(dq[G] < 0):.2f}) | none n={O.sum()} mean dq {dq[O].mean():+.2f}")
print("total contribution difference", diff.sum().round(2))
for u in np.argsort(-diff)[:12]:
    print(f"  u{u:3d} d={d[u]:+.2f} contrib goomba {C[G, u].mean():+.2f} none {C[O, u].mean():+.2f} diff {diff[u]:+.2f} | act goomba {H[G, u].mean():.2f} none {H[O, u].mean():.2f} none-p95 {np.percentile(H[O, u], 95):.2f}")
print("most negative (units that push NOT to jump at goombas, vs none):")
for u in np.argsort(diff)[:6]:
    print(f"  u{u:3d} d={d[u]:+.2f} contrib goomba {C[G, u].mean():+.2f} none {C[O, u].mean():+.2f} diff {diff[u]:+.2f} | act goomba {H[G, u].mean():.2f} none {H[O, u].mean():.2f}")
