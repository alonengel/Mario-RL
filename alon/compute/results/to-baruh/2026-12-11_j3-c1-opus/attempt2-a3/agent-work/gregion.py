"""Mean of candidate 'goomba close' features for states with a ground goomba 15-35 px ahead, by level region."""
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
regions = [(200, 330), (600, 740), (760, 900), (1180, 1300), (1430, 1560), (1800, 2100), (2700, 2950)]
feats = [(13, 6, 5), (13, 6, 4), (13, 6, 6), (45, 5, 6), (45, 5, 5), (7, 6, 4), (7, 6, 5)]
print("region      n  | " + " ".join(f"c{c}r{r}k{k}" for c, r, k in feats) + "   (goomba 15-35 px ahead)")
for lo, hi in regions:
    m = (x >= lo) & (x < hi) & (gd >= 15) & (gd < 35)
    m0 = (x >= lo) & (x < hi) & (gd > 150)
    if m.sum() == 0: continue
    print(f"{lo:4d}-{hi:4d} {m.sum():4d} | " + " ".join(f"{F_[m, c, r, k].mean():7.2f}" for c, r, k in feats) + "   | no-goomba: " + " ".join(f"{F_[m0, c, r, k].mean():.2f}" for c, r, k in feats[:4]))
