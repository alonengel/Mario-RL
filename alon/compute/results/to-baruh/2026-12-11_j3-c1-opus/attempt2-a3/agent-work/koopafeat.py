"""Conv features specific to the Koopa approach (x 1615-1660 in games that met the Koopa there) vs all other states."""
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
Fs, xs, es, cs = [], [], [], []
for call in (0, 1, 2):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz")); f = dict(np.load(ROOT / "work" / f"feat_{call:03d}.npz")); ok = f["ok"]
    Fs.append(f["feat"][ok]); xs.append(t["x_before"][ok]); es.append(t["episode"][ok]); cs.append(np.full(ok.sum(), call))
F_ = np.concatenate(Fs).reshape(-1, 64, 7, 7); x = np.concatenate(xs)
K = (x >= 1615) & (x <= 1660)
O = (x < 1560) | (x > 1760)
print("koopa-approach states", K.sum(), "others", O.sum())
Mk, Mo = F_[K].mean(0), F_[O].mean(0)
p99 = np.percentile(F_[O].reshape(O.sum(), -1), 99.5, axis=0).reshape(64, 7, 7)
score = (Mk - p99)
for k in np.argsort(-score.reshape(-1))[:12]:
    c, r, cc = np.unravel_index(k, (64, 7, 7))
    v = F_[K, c, r, cc]
    # profile by x within approach
    prof = " ".join(f"{F_[(x >= b) & (x < b + 10), c, r, cc].mean():.2f}" for b in range(1580, 1700, 10))
    print(f"  ch{c:2d} r{r} c{cc}: koopa mean {Mk[c, r, cc]:.2f} (frac>0.3 {np.mean(v > 0.3):.2f}) | others mean {Mo[c, r, cc]:.3f} p99.5 {p99[c, r, cc]:.2f} | by x 1580..1690: {prof}")
