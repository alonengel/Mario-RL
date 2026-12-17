"""Contrast TAKEOFF (first decision after leaving the ground: since_ground==1, rising, h 4..25) against
LATE DESCENT (falling, h 4..30) and LANDING/GROUND (h<4), all x, and also restricted to x 600..720.
Reports conv features and hidden units with the best separation (difference of means / pooled sd), and the
overlap (min over TAKEOFF vs max over others)."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ph = np.load(ROOT / "work" / "agents" / "pipe3" / "phases.npz")
fz = np.load(ROOT / "work" / "cache" / "feat000.npz")
F = fz["feat"].astype(np.float32)
exact = fz["exact"]
x = t["x_before"]
H = t["hidden"].astype(np.float32)
h, hprev, phase, sg = ph["h"], ph["hprev"], ph["phase"], ph["since_ground"]
dh = h - hprev
for lo, hi in ((0, 3200), (600, 720)):
    reg = exact & (x >= lo) & (x <= hi) & np.isfinite(h)
    TO = reg & (sg == 1) & (dh > 3) & (h >= 4) & (h <= 25)
    LD = reg & (dh < -3) & (h >= 4) & (h <= 30)
    GR = reg & (h < 4)
    print(f"=== x {lo}-{hi}: TAKEOFF {TO.sum()}  LATE-DESCENT {LD.sum()}  GROUND {GR.sum()}")
    for name, M in (("feature", F), ("unit", H)):
        mt, ml, mg = M[TO].mean(0), M[LD].mean(0), M[GR].mean(0)
        st = M[TO].std(0)
        sl = M[LD].std(0)
        d = (mt - ml) / (np.sqrt(0.5 * (st ** 2 + sl ** 2)) + 1e-3)
        print(f"  top {name}s by takeoff-vs-descent separation:")
        for f in np.argsort(-d)[:12]:
            lab = f"({f // 49},{(f % 49) // 7},{f % 7})" if name == "feature" else ""
            print(f"    {name} {f:4d}{lab:10s} TO {mt[f]:6.2f} (min {M[TO, f].min():5.2f})  LD {ml[f]:6.2f} (max {M[LD, f].max():5.2f})  GR {mg[f]:6.2f}  d {d[f]:5.2f}  frac>0 all {(M[exact, f] > 0).mean():.2f}")
