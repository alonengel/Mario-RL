"""Per-state pit signals S6=ch40+ch43 @(r6,c6), S5=@(r6,c5) for states with a pit within 110 px."""
import sys
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz"))
p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz"))
f = dict(np.load(ROOT / "work" / f"feat_{call:03d}.npz"))
F_, ok = f["feat"].reshape(-1, 64, 7, 7), f["ok"]
x, a, ep = t["x_before"], t["action"], t["episode"]
q = t["q"].astype(float); dq = q[:, 1] - q[:, 0]
h = np.where(p["bottom"] >= 0, 72 - p["bottom"], 99)
pits = [(1104, 1136), (1376, 1424), (2448, 2480)]
def pit_dist(xx):
    ds = [p0 - xx for p0, p1 in pits if p0 - xx >= -40]
    return min(ds) if ds else 9999
dp = np.array([pit_dist(v) for v in x])
S6 = F_[:, 40, 6, 6] + F_[:, 43, 6, 6]
S5 = F_[:, 40, 6, 5] + F_[:, 43, 6, 5]
S4 = F_[:, 40, 6, 4] + F_[:, 43, 6, 4]
sel = np.flatnonzero(ok & (dp >= 20) & (dp <= 110))
for b0 in range(20, 111, 7):
    s = sel[(dp[sel] >= b0) & (dp[sel] < b0 + 7)]
    g = s[h[s] <= 3]
    if len(s) == 0: continue
    print(f"dp {b0:3d}-{b0+6:3d}: n={len(s):3d}  S6 [min {S6[s].min():.2f} med {np.median(S6[s]):.2f} max {S6[s].max():.2f}]  "
          f"S5 [min {S5[s].min():.2f} med {np.median(S5[s]):.2f} max {S5[s].max():.2f}]  S6-S5 [min {(S6-S5)[s].min():+.2f} med {np.median((S6-S5)[s]):+.2f} max {(S6-S5)[s].max():+.2f}]")
print()
pid = np.array([next((k for k, (p0, p1) in enumerate(pits) if p0 - xx >= -40), -1) for xx in x])
for k in (0, 1):
    print(f"pit {k}: per-state (dp, S6, S5, mario_left_col)")
    s = sel[pid[sel] == k]
    s = s[(dp[s] >= 40) & (dp[s] <= 96)]
    for b0 in range(40, 97, 7):
        ss = s[(dp[s] >= b0) & (dp[s] < b0 + 7)]
        print(f"  dp {b0}-{b0+6}: " + " ".join(f"{S6[i]:.1f}/{S5[i]:.1f}/{p['left'][i]}" for i in ss[:16]))
