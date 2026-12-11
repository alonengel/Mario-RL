"""Conv features vs distance to the next pipe ahead (pipe left edges 448, 608, 736, 912), on-ground states, calls 0-2."""
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
Fs, xs, hs = [], [], []
for call in (0, 1, 2):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz")); f = dict(np.load(ROOT / "work" / f"feat_{call:03d}.npz"))
    p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz")); ok = f["ok"]
    Fs.append(f["feat"][ok]); xs.append(t["x_before"][ok]); hs.append(np.where(p["bottom"] >= 0, 72 - p["bottom"], 99)[ok])
F_ = np.concatenate(Fs).reshape(-1, 64, 7, 7); x = np.concatenate(xs); h = np.concatenate(hs)
pipes = [448, 608, 736, 912]
def pd(xx):
    ds = [p - 16 - xx for p in pipes if p - 16 - xx >= -2]  # distance from Mario's right edge (x+16) to the pipe
    return min(ds) if ds else 9999
dpp = np.array([pd(v) for v in x])
gnd = h <= 3
groups = {"0-15": (dpp >= 0) & (dpp < 15), "15-35": (dpp >= 15) & (dpp < 35), "35-55": (dpp >= 35) & (dpp < 55),
          "55-80": (dpp >= 55) & (dpp < 80), "80-110": (dpp >= 80) & (dpp < 110), "far": (dpp > 200) & (x > 150) & (x < 1000)}
for k in groups: print(k, (groups[k] & gnd).sum(), end="; ")
print()
M0 = F_[groups["far"] & gnd].mean(0); S0 = F_[groups["far"] & gnd].std(0) + 0.05
for name in ("15-35", "35-55", "55-80"):
    m = groups[name] & gnd
    z = (F_[m].mean(0) - M0) / S0
    print(f"\npipe {name} px ahead: top features (z vs far)")
    for k in np.argsort(-z.reshape(-1))[:8]:
        c, r, cc = np.unravel_index(k, (64, 7, 7))
        vals = " ".join(f"{F_[groups[g] & gnd, c, r, cc].mean():.2f}" for g in groups)
        print(f"  ch{c:2d} r{r} c{cc}: z {z[c, r, cc]:+.1f} | means {list(groups)}: {vals}")
