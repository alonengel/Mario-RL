"""Profile hidden units over the level: mean activation by x-bin, split on-ground/in-air. usage: profile.py CALL unit [unit...]"""
import sys
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
call = int(sys.argv[1]); units = [int(u) for u in sys.argv[2:]]
w = dict(np.load(ROOT / "base.npz"))
d = (w["9.weight"][1] - w["9.weight"][0]).astype(np.float64)
t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz"))
p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz"))
H = t["hidden"].astype(np.float64); x = t["x_before"]
q = t["q"].astype(float); dq = q[:, 1] - q[:, 0]
h = np.where(p["bottom"] >= 0, 72 - p["bottom"], 99)
ground = (h <= 3)
air = (h > 5) & (h < 99)
bins = np.arange(0, 2101, 50)
print("units:", units, "d:", [round(d[u], 2) for u in units])
print(" x-bin   | ground: n  dq   J%  " + " ".join(f"u{u:<5d}" for u in units) + " | air: n  dq   J%  " + " ".join(f"u{u:<5d}" for u in units))
for b0, b1 in zip(bins[:-1], bins[1:]):
    sel = (x >= b0) & (x < b1)
    g, a = sel & ground, sel & air
    def fmt(m):
        if m.sum() == 0:
            return f"{0:4d}  {'':5s} {'':4s}" + " " * (7 * len(units))
        return f"{m.sum():4d} {dq[m].mean():+5.1f} {100 * t['action'][m].mean():3.0f}% " + " ".join(f"{H[m, u].mean():5.2f} " for u in units)
    print(f"{b0:4d}-{b1:4d} | {fmt(g)} | {fmt(a)}")
