"""Conv features that distinguish 'stuck against a pipe' (x unchanged, at x=434/594/722/898) from everything else."""
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
Fs, st, xs, cl = [], [], [], []
for call in (0, 1):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz")); f = dict(np.load(ROOT / "work" / f"feat_{call:03d}.npz"))
    x, ep = t["x_before"], t["episode"]; N = len(x)
    stuck = np.zeros(N, bool)
    for i in range(1, N):
        stuck[i] = ep[i] == ep[i - 1] and x[i] == x[i - 1] and x[i] in (434, 594, 722, 898)
    ok = f["ok"]
    Fs.append(f["feat"][ok]); st.append(stuck[ok]); xs.append(x[ok]); cl.append(np.full(ok.sum(), call))
F_ = np.concatenate(Fs).reshape(-1, 64, 7, 7); stuck = np.concatenate(st); x = np.concatenate(xs)
other = ~stuck & ~np.isin(x, [434, 594, 722, 898])
print("stuck states", stuck.sum(), "other", other.sum())
for px in (434, 594, 722, 898):
    print(f"  stuck at {px}: {(stuck & (x == px)).sum()}")
Ms, Mo = F_[stuck].mean(0), F_[other].mean(0)
sd = F_[other].std(0) + 0.05
z = (Ms - Mo) / sd
for k in np.argsort(-z.reshape(-1))[:15]:
    c, r, cc = np.unravel_index(k, (64, 7, 7))
    v_st = [F_[stuck & (x == px), c, r, cc].mean() for px in (434, 594, 722, 898)]
    print(f" ch{c:2d} r{r} c{cc}: z={z[c, r, cc]:+.1f} stuck mean {Ms[c, r, cc]:.2f} (per pipe {np.round(v_st, 2)}) other mean {Mo[c, r, cc]:.3f} p99 {np.percentile(F_[other, c, r, cc], 99):.2f} max {F_[other, c, r, cc].max():.2f}")
