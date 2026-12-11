"""First goomba (x 240-305): conv features higher when the goomba is 0-20 px ahead than when 30-80 px ahead."""
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
Fs, gs, xs = [], [], []
for call in (0, 1, 2):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz")); f = dict(np.load(ROOT / "work" / f"feat_{call:03d}.npz"))
    gp = dict(np.load(ROOT / "work" / f"goomba_{call:03d}.npz")); ok = f["ok"]
    Fs.append(f["feat"][ok]); gs.append(gp["gcol"][ok]); xs.append(t["x_before"][ok])
F_ = np.concatenate(Fs).reshape(-1, 64, 7, 7); gcol = np.concatenate(gs); x = np.concatenate(xs)
gd = np.where(gcol >= 0, (gcol - 44) / 0.328, 999)
reg = (x >= 240) & (x <= 305)
near = reg & (gd >= 0) & (gd < 20); far = reg & (gd >= 30) & (gd < 80)
print("near", near.sum(), "far", far.sum())
Mn, Mf = F_[near].mean(0), F_[far].mean(0)
sd = np.sqrt(0.5 * (F_[near].var(0) + F_[far].var(0))) + 0.05
z = (Mn - Mf) / sd
allp99 = np.percentile(F_.reshape(len(F_), -1), 99, axis=0).reshape(64, 7, 7)
for k in np.argsort(-z.reshape(-1))[:10]:
    c, r, cc = np.unravel_index(k, (64, 7, 7))
    print(f"  ch{c:2d} r{r} c{cc}: near {Mn[c, r, cc]:.2f} (frac>0.2 {np.mean(F_[near, c, r, cc] > 0.2):.2f}) far {Mf[c, r, cc]:.2f} | global p99 {allp99[c, r, cc]:.2f} | z {z[c, r, cc]:+.2f}")
