"""Conv features separating 'falling, close to the ground' from 'rising, close to the ground' (Mario 2-12 rows up)."""
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
Fs, vys, hs, nxt = [], [], [], []
for call in (0, 1, 2):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz")); f = dict(np.load(ROOT / "work" / f"feat_{call:03d}.npz"))
    p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz"))
    ep, b = t["episode"], p["bottom"]; N = len(ep)
    vy = np.full(N, np.nan)
    for i in range(1, N):
        if ep[i] == ep[i - 1] and b[i] >= 0 and b[i - 1] >= 0:
            vy[i] = b[i] - b[i - 1]
    ok = f["ok"]
    Fs.append(f["feat"][ok]); vys.append(vy[ok]); hs.append(np.where(b >= 0, 72 - b, 99)[ok])
F_ = np.concatenate(Fs).reshape(-1, 64, 7, 7); vy = np.concatenate(vys); h = np.concatenate(hs)
low = (h >= 2) & (h <= 12)
fall = low & (vy >= 3); rise = low & (vy <= -3); gnd = (h <= 1) & (np.abs(np.nan_to_num(vy, nan=9)) <= 1)
print("falling-low", fall.sum(), "rising-low", rise.sum(), "ground", gnd.sum())
Mf, Mr, Mg = F_[fall].mean(0), F_[rise].mean(0), F_[gnd].mean(0)
sd = np.sqrt(0.5 * (F_[fall].var(0) + F_[rise].var(0))) + 0.05
z = (Mf - Mr) / sd
print("features higher when FALLING low (vs rising low):")
for k in np.argsort(-z.reshape(-1))[:12]:
    c, r, cc = np.unravel_index(k, (64, 7, 7))
    print(f"  ch{c:2d} r{r} c{cc}: fall {Mf[c, r, cc]:.2f} rise {Mr[c, r, cc]:.2f} ground {Mg[c, r, cc]:.2f}  z {z[c, r, cc]:+.2f}  frac>0.3: fall {np.mean(F_[fall, c, r, cc] > 0.3):.2f} rise {np.mean(F_[rise, c, r, cc] > 0.3):.2f} gnd {np.mean(F_[gnd, c, r, cc] > 0.3):.2f}")
print("features higher when RISING low:")
for k in np.argsort(z.reshape(-1))[:6]:
    c, r, cc = np.unravel_index(k, (64, 7, 7))
    print(f"  ch{c:2d} r{r} c{cc}: fall {Mf[c, r, cc]:.2f} rise {Mr[c, r, cc]:.2f} ground {Mg[c, r, cc]:.2f}  z {z[c, r, cc]:+.2f}")
