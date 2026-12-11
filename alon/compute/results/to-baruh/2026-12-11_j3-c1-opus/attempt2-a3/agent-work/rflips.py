"""In-air J->0 flips caused by R, classified by vertical motion (fast rise = dangerous)."""
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
for gate in (10.0, 0.0):
    tot = {"fast_rise": 0, "slow_rise/apex": 0, "descent": 0, "ground": 0, "unknown": 0}
    where = []
    for call in (0, 1, 2):
        t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz")); f = dict(np.load(ROOT / "work" / f"feat_{call:03d}.npz"))
        p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz"))
        F = f["feat"].reshape(-1, 64, 7, 7); ok = f["ok"]; ep, x = t["episode"], t["x_before"]
        q = t["q"].astype(float); dq = q[:, 1] - q[:, 0]; h = np.where(p["bottom"] >= 0, 72 - p["bottom"], 99)
        R = np.maximum(0, 10 * (F[:, 8, 5, 4] - 0.65) - gate * F[:, 7, 4, 3]); R[~ok] = 0
        for i in np.flatnonzero((dq > 0) & (dq - R <= 0)):
            if i == 0 or ep[i - 1] != ep[i] or h[i] == 99 or h[i - 1] == 99:
                tot["unknown"] += 1; continue
            dh = h[i] - h[i - 1]
            if h[i] <= 2: k = "ground"
            elif dh >= 3: k = "fast_rise"
            elif dh >= 0: k = "slow_rise/apex"
            else: k = "descent"
            tot[k] += 1
            if k == "fast_rise": where.append((call, ep[i], x[i], h[i - 1], h[i]))
    print(f"gate {gate}: flips {tot}")
    print("   fast-rise flips:", where[:12])
