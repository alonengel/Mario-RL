"""Pipe 3 (x=722 blocked): features high on a fraction of STANDING decisions and ~never in-air at x 700-722."""
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
Fs, st, ai = [], [], []
for call in (0, 1, 2):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz")); f = dict(np.load(ROOT / "work" / f"feat_{call:03d}.npz"))
    p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz")); ok = f["ok"]; ep, x = t["episode"], t["x_before"]
    h = np.where(p["bottom"] >= 0, 72 - p["bottom"], 99); N = len(x)
    stand = np.zeros(N, bool); air = np.zeros(N, bool)
    for i in range(1, N):
        if ep[i] != ep[i - 1]: continue
        stand[i] = x[i] == 722 and x[i - 1] == 722 and h[i] <= 1 and h[i - 1] <= 1
        air[i] = 690 <= x[i] <= 722 and 3 <= h[i] < 40
    Fs.append(f["feat"][ok]); st.append(stand[ok]); ai.append(air[ok])
F_ = np.concatenate(Fs); stand = np.concatenate(st); air = np.concatenate(ai)
print("standing at pipe 3:", stand.sum(), " in air near pipe 3:", air.sum())
res = []
for k in range(3136):
    v, va = F_[stand, k], F_[air, k]
    if v.max() <= 0.1: continue
    for q in (40, 50, 60, 70):
        th = max(np.percentile(v, q), va.max() if len(va) else 0)
        fg = np.mean(v > th)
        if fg >= 0.15:
            res.append((-fg, k, th, np.mean(va > th)))
res.sort()
for negfg, k, th, fa in res[:10]:
    c, r, cc = np.unravel_index(k, (64, 7, 7))
    print(f"  ch{c:2d} r{r} c{cc}: th {th:.2f} standing frac>th {-negfg:.2f} in-air frac>th {fa:.3f}")
