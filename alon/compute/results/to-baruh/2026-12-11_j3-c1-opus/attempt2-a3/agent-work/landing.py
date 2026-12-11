"""Features separating 'last decision before touchdown' (in air, next state on ground) from on-ground and from rising."""
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
Fs, lab = [], []
for call in (0, 1, 2):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz")); f = dict(np.load(ROOT / "work" / f"feat_{call:03d}.npz"))
    p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz")); ok = f["ok"]; ep = t["episode"]; b = p["bottom"]
    h = np.where(b >= 0, 72 - b, 99); N = len(ep)
    L = np.zeros(N, int)  # 1 = pre-landing (air now, ground next), 2 = ground (ground now and before), 3 = rising (h increasing, low)
    for i in range(1, N - 1):
        if ep[i + 1] != ep[i] or ep[i - 1] != ep[i]: continue
        if 3 < h[i] < 30 and h[i + 1] <= 2 and h[i - 1] > h[i]: L[i] = 1
        elif h[i] <= 1 and h[i - 1] <= 1: L[i] = 2
        elif 3 < h[i] < 20 and h[i - 1] < h[i] and h[i - 1] <= 3: L[i] = 3   # first decision after takeoff
    Fs.append(f["feat"][ok]); lab.append(L[ok])
F_ = np.concatenate(Fs).reshape(-1, 64, 7, 7); L = np.concatenate(lab)
pre, gnd, ris = L == 1, L == 2, L == 3
print("pre-landing", pre.sum(), "ground", gnd.sum(), "just-rising", ris.sum())
Mp, Mg, Mr = F_[pre].mean(0), F_[gnd].mean(0), F_[ris].mean(0)
sd = np.sqrt((F_[pre].var(0) + F_[gnd].var(0) + F_[ris].var(0)) / 3) + 0.05
z = (Mp - np.maximum(Mg, Mr)) / sd
for k in np.argsort(-z.reshape(-1))[:12]:
    c, r, cc = np.unravel_index(k, (64, 7, 7))
    print(f"  ch{c:2d} r{r} c{cc}: pre-landing {Mp[c, r, cc]:.2f} (frac>0.2 {np.mean(F_[pre, c, r, cc] > 0.2):.2f}) | ground {Mg[c, r, cc]:.2f} (frac {np.mean(F_[gnd, c, r, cc] > 0.2):.2f}) | rising {Mr[c, r, cc]:.2f} (frac {np.mean(F_[ris, c, r, cc] > 0.2):.2f}) z {z[c, r, cc]:+.2f}")
