"""Find conv features that fire narrowly at a level location window [x0,x1] in all games and ~never elsewhere."""
import sys
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
x0, x1 = int(sys.argv[1]), int(sys.argv[2])
Fs, xs, hs = [], [], []
for call in (0, 1, 2, 3):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz")); f = dict(np.load(ROOT / "work" / f"feat_{call:03d}.npz"))
    p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz")); ok = f["ok"]
    Fs.append(f["feat"][ok]); xs.append(t["x_before"][ok]); hs.append(np.where(p["bottom"] >= 0, 72 - p["bottom"], 99)[ok])
F_ = np.concatenate(Fs); x = np.concatenate(xs); h = np.concatenate(hs)
inw = (x >= x0) & (x <= x1)
outw = (x < x0 - 25) | (x > x1 + 25)
print("in-window states", inw.sum(), "outside", outw.sum())
res = []
for k in range(3136):
    v = F_[inw, k]
    if np.median(v) <= 0.05: continue
    mx_out = np.percentile(F_[outw, k], 99.9)
    frac_in = np.mean(v > mx_out)
    res.append((-frac_in, k, mx_out, np.median(v)))
res.sort()
for negf, k, mo, med in res[:12]:
    c, r, cc = np.unravel_index(k, (64, 7, 7))
    prof = " ".join(f"{F_[(x >= b) & (x < b + 10), k].mean():.2f}" for b in range(x0 - 40, x1 + 40, 10))
    print(f"  ch{c:2d} r{r} c{cc}: in-window frac>outside-p99.9({mo:.2f}) = {-negf:.2f}, in-window median {med:.2f} | profile {x0 - 40}..: {prof}")
