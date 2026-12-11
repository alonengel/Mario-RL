"""Pipe 2 standing-stuck: features that are periodic in runs where ch8(r5,c4) stays low (eps 8, 19), never high in air near pipe 2."""
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
t = dict(np.load(ROOT / "log/calls/003/trace.npz")); f = dict(np.load(ROOT / "work/feat_003.npz")); p = dict(np.load(ROOT / "work/pos_003.npz"))
F = f["feat"]; ep, x = t["episode"], t["x_before"]; h = np.where(p["bottom"] >= 0, 72 - p["bottom"], 99)
# runs in call 3 are the same as call 2 for x < ~600
run19 = np.flatnonzero((ep == 19) & (x == 594))[3:40]
run8 = np.flatnonzero((ep == 8) & (x == 594))[2:9]
Fs, hs, xs = [], [], []
for call in (0, 1, 2, 3):
    tt = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz")); ff = dict(np.load(ROOT / "work" / f"feat_{call:03d}.npz"))
    pp = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz")); ok = ff["ok"]
    Fs.append(ff["feat"][ok]); hs.append(np.where(pp["bottom"] >= 0, 72 - pp["bottom"], 99)[ok]); xs.append(tt["x_before"][ok])
FA = np.concatenate(Fs); hA = np.concatenate(hs); xA = np.concatenate(xs)
air_near = (xA >= 560) & (xA <= 640) & (hA >= 3) & (hA < 60)
away = (xA < 540) | (xA > 650)
res = []
for k in range(3136):
    v = F[run19, k]
    if v.max() < 0.3: continue
    th = max(np.percentile(FA[air_near, k], 98), np.percentile(FA[away, k], 99.5))
    frac = np.mean(v > th)
    if 0.15 <= frac <= 0.7:
        res.append((frac, k, th))
res.sort(reverse=True)
for frac, k, th in res[:10]:
    c, r, cc = np.unravel_index(k, (64, 7, 7))
    print(f"ch{c:2d} r{r} c{cc}: thr {th:.2f}  ep19 frac>thr {frac:.2f}  ep8 frac {np.mean(F[run8, k] > th):.2f} | ep19 series {np.round(F[run19[:14], k], 2)}")
