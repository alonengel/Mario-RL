"""Per-pipe profile of candidate 'pipe close' features for d = pipe_left-16-x in [-2, 62]."""
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
Fs, xs = [], []
for call in (0, 1, 2):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz")); f = dict(np.load(ROOT / "work" / f"feat_{call:03d}.npz")); ok = f["ok"]
    Fs.append(f["feat"][ok]); xs.append(t["x_before"][ok])
F_ = np.concatenate(Fs).reshape(-1, 64, 7, 7); x = np.concatenate(xs)
cands = [(22, 5, 5), (9, 5, 5), (60, 5, 5), (62, 4, 4), (3, 4, 5), (25, 6, 3), (62, 5, 3), (8, 5, 4), (34, 5, 3), (12, 5, 5)]
for pipe in (448, 608, 736, 912):
    print(f"pipe {pipe}: d-bin  n | " + " ".join(f"c{c}r{r}k{k}" for c, r, k in cands))
    for b0 in [-2, 0, 7, 14, 21, 28, 35, 42, 49, 56]:
        b1 = b0 + 2 if b0 == -2 else b0 + 7
        d = pipe - 16 - x
        m = (d >= b0) & (d < b1)
        if m.sum() == 0: continue
        print(f"   {b0:3d}..{b1 - 1:3d} {m.sum():4d} | " + " ".join(f"{F_[m, c, r, k].mean():7.2f}" for c, r, k in cands))
