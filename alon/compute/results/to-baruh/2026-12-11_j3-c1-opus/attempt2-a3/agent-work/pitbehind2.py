"""ch40+ch43 bottom-row columns 0..3 while Mario is over / just past each pit, ascending vs other."""
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
rows = []
for call in (0, 1):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz"))
    f = dict(np.load(ROOT / "work" / f"feat_{call:03d}.npz"))
    p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz"))
    ok = f["ok"]; b = p["bottom"]; ep = t["episode"]
    vy = np.full(len(ep), np.nan)
    for i in range(1, len(ep)):
        if ep[i] == ep[i - 1] and b[i] >= 0 and b[i - 1] >= 0: vy[i] = b[i] - b[i - 1]
    rows.append((f["feat"][ok].reshape(-1, 64, 7, 7), t["x_before"][ok], vy[ok], np.where(b >= 0, 72 - b, 99)[ok]))
F_ = np.concatenate([r[0] for r in rows]); x = np.concatenate([r[1] for r in rows]); vy = np.concatenate([r[2] for r in rows]); h = np.concatenate([r[3] for r in rows])
for (p0, p1) in [(1104, 1136), (1376, 1424)]:
    print(f"pit {p0}-{p1}: x-range | n | S0 S1 S2 S3 mean (max) | n ascending, their S0 max, S1 max")
    for b0 in range(p0 - 20, p1 + 70, 8):
        m = (x >= b0) & (x < b0 + 8)
        if m.sum() == 0: continue
        S = [F_[m, 40, 6, c] + F_[m, 43, 6, c] for c in range(4)]
        asc = m & (vy <= -2) & (h > 3) & (h < 40)
        Sa0 = (F_[asc, 40, 6, 0] + F_[asc, 43, 6, 0]); Sa1 = (F_[asc, 40, 6, 1] + F_[asc, 43, 6, 1])
        print(f"  {b0:5d}-{b0 + 7:5d} | {m.sum():3d} | " + " ".join(f"{s.mean():.2f}({s.max():.2f})" for s in S) + f" | {asc.sum():3d} {Sa0.max() if asc.sum() else 0:.2f} {Sa1.max() if asc.sum() else 0:.2f}")
