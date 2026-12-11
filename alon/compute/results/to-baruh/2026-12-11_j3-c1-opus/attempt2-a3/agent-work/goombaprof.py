import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
Fs, gs, hs, xs, cs = [], [], [], [], []
for call in (0, 1):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz"))
    p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz"))
    f = dict(np.load(ROOT / "work" / f"feat_{call:03d}.npz"))
    gp = dict(np.load(ROOT / "work" / f"goomba_{call:03d}.npz"))
    ok = f["ok"]
    Fs.append(f["feat"][ok]); gs.append(gp["gcol"][ok]); hs.append(np.where(p["bottom"] >= 0, 72 - p["bottom"], 99)[ok]); xs.append(t["x_before"][ok]); cs.append(gp["gcount"][ok])
F_ = np.concatenate(Fs).reshape(-1, 64, 7, 7); gcol = np.concatenate(gs); h = np.concatenate(hs); x = np.concatenate(xs)
gd = np.where(gcol >= 0, (gcol - 44) / 0.328, 999)
nearpit = np.zeros(len(x), bool)
for p0, p1 in [(1104, 1136), (1376, 1424)]:
    nearpit |= (x > p0 - 130) & (x < p1 + 20)
cand = [(13, 6, 3), (13, 6, 4), (13, 6, 5), (13, 6, 6), (13, 5, 5), (13, 5, 6), (45, 5, 5), (45, 5, 6), (45, 6, 6), (7, 6, 4), (7, 6, 5), (7, 6, 6)]
print("g-bin    n   | " + " ".join(f"{c}r{r}c{k}" for c, r, k in cand))
for b0 in list(range(-10, 130, 10)) + [998]:
    m = ~nearpit & (gd >= b0) & (gd < b0 + 10) if b0 < 998 else ~nearpit & (gd > 900)
    if m.sum() == 0: continue
    print(f"{b0:4d}  {m.sum():5d} | " + " ".join(f"{F_[m, c, r, k].mean():7.2f}" for c, r, k in cand))
