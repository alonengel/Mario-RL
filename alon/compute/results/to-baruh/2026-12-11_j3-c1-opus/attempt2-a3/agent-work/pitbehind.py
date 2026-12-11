"""Profile ch40/ch43 (bottom row) when a pit is BEHIND Mario: distance past the pit's far edge."""
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
rows = []
for call in (0, 1):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz"))
    f = dict(np.load(ROOT / "work" / f"feat_{call:03d}.npz"))
    p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz"))
    q = t["q"].astype(float)
    rows.append((f["feat"][f["ok"]].reshape(-1, 64, 7, 7), t["x_before"][f["ok"]], np.where(p["bottom"] >= 0, 72 - p["bottom"], 99)[f["ok"]], (q[:, 1] - q[:, 0])[f["ok"]], t["action"][f["ok"]]))
F_ = np.concatenate([r[0] for r in rows]); x = np.concatenate([r[1] for r in rows]); h = np.concatenate([r[2] for r in rows]); dq = np.concatenate([r[3] for r in rows]); a = np.concatenate([r[4] for r in rows])
for (p0, p1) in [(1104, 1136), (1376, 1424)]:
    print(f"pit {p0}-{p1}: x - pit_end  | S0 S1 S2 S3 (=ch40+ch43 @ r6 c0..c3) | ground-n  J-rate  mean dq")
    for b0 in range(-10, 131, 10):
        m = (x - p1 >= b0) & (x - p1 < b0 + 10)
        if m.sum() == 0: continue
        S = [(F_[m, 40, 6, c] + F_[m, 43, 6, c]).mean() for c in range(4)]
        g = m & (h <= 3)
        print(f"   {b0:4d}..{b0 + 9:4d} n={m.sum():3d} | " + " ".join(f"{s:.2f}" for s in S) + f" | {g.sum():3d}  {a[g].mean() if g.sum() else 0:.2f}  {dq[g].mean() if g.sum() else 0:+.2f}")
