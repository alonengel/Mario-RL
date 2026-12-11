"""Per-distance profile of pipe channels (feature row 5): distance d = pipe_left - 16 - x (Mario's right edge to pipe)."""
import sys
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
Fs, xs, hs, dqs, acts = [], [], [], [], []
for call in (0, 1, 2):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz")); f = dict(np.load(ROOT / "work" / f"feat_{call:03d}.npz"))
    p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz")); ok = f["ok"]; q = t["q"].astype(float)
    Fs.append(f["feat"][ok]); xs.append(t["x_before"][ok]); hs.append(np.where(p["bottom"] >= 0, 72 - p["bottom"], 99)[ok])
    dqs.append((q[:, 1] - q[:, 0])[ok]); acts.append(t["action"][ok])
F_ = np.concatenate(Fs).reshape(-1, 64, 7, 7); x = np.concatenate(xs); h = np.concatenate(hs); dq = np.concatenate(dqs); a = np.concatenate(acts)
pipes = [448, 608, 736, 912]
def pd(xx):
    ds = [p - 16 - xx for p in pipes if p - 16 - xx >= -2]
    return min(ds) if ds else 9999
d = np.array([pd(v) for v in x])
cands = [(9, 5, 6), (7, 5, 6), (60, 5, 6), (63, 6, 5), (9, 5, 5), (7, 5, 5), (60, 5, 5), (22, 5, 6), (22, 5, 5), (3, 4, 5)]
print("d-bin   n  | " + " ".join(f"c{c}r{r}k{k}" for c, r, k in cands) + " | on-ground J-rate / mean dq")
for b0 in range(-7, 130, 7):
    m = (d >= b0) & (d < b0 + 7)
    if m.sum() == 0: continue
    g = m & (h <= 3)
    print(f"{b0:4d} {m.sum():4d} | " + " ".join(f"{F_[m, c, r, k].mean():7.2f}" for c, r, k in cands) + f" | {a[g].mean() if g.sum() else 0:.2f} {dq[g].mean() if g.sum() else 0:+.2f} (n {g.sum()})")
away = (d > 200) | (x > 1000)
print("away (d>200 or x>1000): " + " ".join(f"{F_[away, c, r, k].mean():.3f}/p99 {np.percentile(F_[away, c, r, k], 99):.2f}" for c, r, k in cands))
