"""Do hidden units / conv features distinguish the landing frame (first decision on the ground after being in the air)
from the second decision on the ground? Region x 600..721 (and all x)."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ph = np.load(ROOT / "work" / "agents" / "pipe3" / "phases.npz")
fz = np.load(ROOT / "work" / "cache" / "feat000.npz")
F = fz["feat"].astype(np.float32)
exact = fz["exact"]
H = t["hidden"].astype(np.float32)
x = t["x_before"]
h, hprev = ph["h"], ph["hprev"]
N = len(x)
ep = t["episode"]
hp2 = np.full(N, np.nan)
same2 = np.r_[False, False, ep[2:] == ep[:-2]]
hp2[2:] = np.where(same2[2:], h[:-2], np.nan)
for lo, hi in ((600, 721), (0, 3200)):
    reg = exact & (x >= lo) & (x <= hi) & np.isfinite(h) & np.isfinite(hprev)
    LAND = reg & (h < 4) & (hprev >= 8)
    GR2 = reg & (h < 4) & (hprev < 4) & (hp2 >= 8)
    print(f"=== x {lo}-{hi}: LAND {LAND.sum()} GR2 {GR2.sum()}")
    for name, M in (("unit", H), ("feat", F)):
        a, b = M[LAND].mean(0), M[GR2].mean(0)
        sa, sb = M[LAND].std(0), M[GR2].std(0)
        d = (a - b) / (np.sqrt(0.5 * (sa ** 2 + sb ** 2)) + 1e-3)
        for k in np.argsort(-np.abs(d))[:8]:
            lab = f"({k // 49},{(k % 49) // 7},{k % 7})" if name == "feat" else ""
            print(f"   {name} {k:4d}{lab:10s} LAND {a[k]:6.2f} GR2 {b[k]:6.2f} d {d[k]:5.2f}")
