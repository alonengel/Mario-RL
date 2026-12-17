"""For takeoff (sg==1 rising) vs late-descent (falling, h 4..30, the last 1-2 decisions before landing) vs landing
(h<4 with hprev>=4) in x 600..725, find conv features that are ~0 in descent and landing but >0 in takeoff.
Criterion (no fitting): fraction of TO states with feature > thr minus fraction of LD/LAND states with feature > thr."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ph = np.load(ROOT / "work" / "agents" / "pipe3" / "phases.npz")
fz = np.load(ROOT / "work" / "cache" / "feat000.npz")
F = fz["feat"].astype(np.float32)
exact = fz["exact"]
x, ep, step = t["x_before"], t["episode"], t["step"]
h, hprev, sg = ph["h"], ph["hprev"], ph["since_ground"]
dh = h - hprev
reg = exact & (x >= 600) & (x <= 725) & np.isfinite(h)
TO = reg & (sg == 1) & (dh > 3)
TO2 = reg & (sg == 2) & (dh > 3)
LD = reg & (dh < -3) & (h >= 4) & (h <= 30)
LAND = reg & (h < 4) & (hprev >= 4)
GR = reg & (h < 4) & (hprev < 4)
AIR = exact & (h >= 4) & ~TO & ~TO2
print("TO", TO.sum(), "TO2", TO2.sum(), "LD", LD.sum(), "LAND", LAND.sum(), "GR", GR.sum())
for thr in (0.05, 0.3):
    a = (F[TO] > thr).mean(0)
    b = np.maximum((F[LD] > thr).mean(0), (F[LAND] > thr).mean(0))
    s = a - b
    print(f"--- threshold {thr}")
    for f in np.argsort(-s)[:15]:
        c, r, cc = f // 49, (f % 49) // 7, f % 7
        print(f"  feat {f:4d} (ch {c:2d}, r {r}, c {cc}): P(>thr) TO {a[f]:.2f} TO2 {(F[TO2, f] > thr).mean():.2f} LD {(F[LD, f] > thr).mean():.2f} "
              f"LAND {(F[LAND, f] > thr).mean():.2f} GR {(F[GR, f] > thr).mean():.2f} AIRelse {(F[AIR, f] > thr).mean():.2f} all {(F[exact, f] > thr).mean():.2f} | mean TO {F[TO, f].mean():.2f}")
