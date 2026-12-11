"""Find conv features that fire on a fraction (20-60%) of on-ground walking decisions and ~never in the air."""
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
Fs, gw, air = [], [], []
for call in (0, 1, 2):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz")); f = dict(np.load(ROOT / "work" / f"feat_{call:03d}.npz"))
    p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz")); ok = f["ok"]; ep, x = t["episode"], t["x_before"]
    h = np.where(p["bottom"] >= 0, 72 - p["bottom"], 99); N = len(x)
    walk = np.zeros(N, bool); inair = np.zeros(N, bool)
    for i in range(2, N - 1):
        if ep[i - 2] == ep[i] == ep[i + 1]:
            walk[i] = h[i] <= 1 and h[i - 1] <= 1 and h[i - 2] <= 1 and x[i] - x[i - 1] >= 5 and x[i] > 150
            inair[i] = 4 <= h[i] < 40 and x[i] > 150
    Fs.append(f["feat"][ok]); gw.append(walk[ok]); air.append(inair[ok])
F_ = np.concatenate(Fs); walk = np.concatenate(gw); inair = np.concatenate(air)
print("walking states", walk.sum(), "in-air states", inair.sum())
res = []
for k in range(3136):
    c, r, cc = np.unravel_index(k, (64, 7, 7))
    if r < 4 or cc < 2 or cc > 5: continue
    v = F_[walk, k]; va = F_[inair, k]
    if v.max() <= 0: continue
    for q in (50, 60, 70, 80):
        th = np.percentile(v, q)
        if th <= 0.05: continue
        fg, fa = np.mean(v > th), np.mean(va > th)
        res.append((fa, -fg, k, th, fg))
res.sort()
for fa, _, k, th, fg in res[:15]:
    c, r, cc = np.unravel_index(k, (64, 7, 7))
    print(f"  ch{c:2d} r{r} c{cc} th {th:.2f}: frac>th walking {fg:.2f}, in air {fa:.3f}")
