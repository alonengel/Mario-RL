"""Profile hidden units by goomba distance (on ground / in air) and in other contexts, pooled over calls 0-2."""
import sys
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
units = [int(u) for u in sys.argv[1:]]
w = dict(np.load(ROOT / "base.npz")); d = (w["9.weight"][1] - w["9.weight"][0]).astype(float)
Hs, gs, hs, xs = [], [], [], []
for call in (0, 1, 2):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz"))
    p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz")); gp = dict(np.load(ROOT / "work" / f"goomba_{call:03d}.npz"))
    Hs.append(t["hidden"].astype(float)); gs.append(gp["gcol"]); hs.append(np.where(p["bottom"] >= 0, 72 - p["bottom"], 99)); xs.append(t["x_before"])
H = np.concatenate(Hs); gcol = np.concatenate(gs); h = np.concatenate(hs); x = np.concatenate(xs)
gd = np.where(gcol >= 0, (gcol - 44) / 0.328, 999)
gnd = h <= 3
print("units", units, "d", [round(d[u], 2) for u in units])
print("goomba dist | n gnd | ground means            | n air | air means")
for b0 in [-20, -10, 0, 10, 20, 30, 40, 50, 60, 70, 80, 100, 120, 998]:
    b1 = b0 + 10 if b0 < 80 else (b0 + 20 if b0 < 998 else 9999)
    m = (gd >= b0) & (gd < b1)
    g, a = m & gnd, m & ~gnd
    print(f"{b0:5d}-{b1:<5d}| {g.sum():5d} | " + " ".join(f"{H[g, u].mean():5.2f}" for u in units) + f" | {a.sum():5d} | " + " ".join(f"{H[a, u].mean():5.2f}" for u in units))
print("contexts (no goomba within 150 px):")
ng = gd > 150
for name, m in [("x<200", x < 200), ("pipe1 380-447", (x >= 380) & (x < 447)), ("pipe2 540-607", (x >= 540) & (x < 607)), ("pipe3 670-735", (x >= 670) & (x < 735)),
                ("pipe4 850-911", (x >= 850) & (x < 911)), ("pit1 1040-1140", (x >= 1040) & (x < 1140)), ("pit2 1310-1424", (x >= 1310) & (x < 1424)), ("stairs 2100-2500", (x >= 2100) & (x < 2500))]:
    mm = m & ng
    print(f"  {name:18s} n={mm.sum():5d} " + " ".join(f"{H[mm, u].mean():5.2f}(p90 {np.percentile(H[mm, u], 90) if mm.sum() else 0:4.2f})" for u in units))
