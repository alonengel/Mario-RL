"""Per-state S3..S6 (ch40+ch43 at r6, cols 3..6) for states 0-48 px before pits 1 and 2 (calls 0-2)."""
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
for pit in (1104, 1376):
    print(f"pit {pit}: dp -> list of S3/S4/S5/S6 per state (ground states marked g)")
    for call in (2,):
        pass
    rows = {}
    for call in (0, 1, 2):
        t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz")); f = dict(np.load(ROOT / "work" / f"feat_{call:03d}.npz"))
        p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz"))
        F = f["feat"].reshape(-1, 64, 7, 7); ok = f["ok"]; x = t["x_before"]; h = np.where(p["bottom"] >= 0, 72 - p["bottom"], 99)
        for i in np.flatnonzero(ok & (pit - x >= 0) & (pit - x <= 48)):
            S = [F[i, 40, 6, c] + F[i, 43, 6, c] for c in (3, 4, 5, 6)]
            rows.setdefault((pit - x[i]) // 7 * 7, []).append((S, h[i] <= 3))
    for b in sorted(rows):
        vals = rows[b]
        S = np.array([v[0] for v in vals])
        print(f"  dp {b:2d}-{b + 6:2d} n={len(vals):3d}: S3 {np.median(S[:, 0]):.2f} S4 med {np.median(S[:, 1]):.2f} [p10 {np.percentile(S[:, 1], 10):.2f}, p90 {np.percentile(S[:, 1], 90):.2f}] "
              f"S5 med {np.median(S[:, 2]):.2f} [p10 {np.percentile(S[:, 2], 10):.2f}, p90 {np.percentile(S[:, 2], 90):.2f}] S6 med {np.median(S[:, 3]):.2f}")
