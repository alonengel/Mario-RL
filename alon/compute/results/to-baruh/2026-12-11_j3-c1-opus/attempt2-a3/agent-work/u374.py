import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
Hs, gs, hs, xs, eps, cs, acts, dqs = [], [], [], [], [], [], [], []
for call in (0, 1, 2):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz"))
    p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz")); gp = dict(np.load(ROOT / "work" / f"goomba_{call:03d}.npz"))
    Hs.append(t["hidden"][:, 374].astype(float)); gs.append(gp["gcol"]); hs.append(np.where(p["bottom"] >= 0, 72 - p["bottom"], 99)); xs.append(t["x_before"])
    eps.append(t["episode"]); cs.append(np.full(len(t["x_before"]), call)); acts.append(t["action"]); q = t["q"].astype(float); dqs.append(q[:, 1] - q[:, 0])
u = np.concatenate(Hs); gcol = np.concatenate(gs); h = np.concatenate(hs); x = np.concatenate(xs); ep = np.concatenate(eps); call = np.concatenate(cs); a = np.concatenate(acts); dq = np.concatenate(dqs)
gd = np.where(gcol >= 0, (gcol - 44) / 0.328, 999)
print("u374 > 0.3 in", (u > 0.3).sum(), "of", len(u), "states")
hot = u > 0.3
# where: histogram of x for hot states
bins = np.arange(0, 3300, 100)
hist, _ = np.histogram(x[hot], bins)
print("x histogram of u374>0.3:", " ".join(f"{b}:{n}" for b, n in zip(bins[:-1], hist) if n))
# near pits: dp
for p0 in (1104, 1376):
    m = hot & (x > p0 - 120) & (x < p0 + 60)
    print(f" pit {p0}: hot states n={m.sum()}  dp values (pit_start - x):", np.sort(p0 - x[m])[:40])
# hot states with no goomba within 80 and not near pits
nogo = hot & (gd > 80) & ~(((x > 984) & (x < 1160)) | ((x > 1256) & (x < 1430)))
print("hot, no goomba within 80, not near pits:", nogo.sum(), "x:", np.sort(x[nogo])[:60])
