import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
Hs, gs, hs, xs = [], [], [], []
for call in (1, 2, 3):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz")); p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz")); gp = dict(np.load(ROOT / "work" / f"goomba_{call:03d}.npz"))
    Hs.append(t["hidden"].astype(float)); gs.append(gp["gcol"]); hs.append(np.where(p["bottom"] >= 0, 72 - p["bottom"], 99)); xs.append(t["x_before"])
H = np.concatenate(Hs); gcol = np.concatenate(gs); h = np.concatenate(hs); x = np.concatenate(xs)
gd = np.where(gcol >= 0, (gcol - 44) / 0.328, 999)
gnd = h <= 2
def dp(v):
    ds = [p0 - v for p0 in (1104, 1376) if p0 - v >= -5]; return min(ds) if ds else 9999
def dpp(v):
    ds = [p - 16 - v for p in (448, 608, 736, 912) if p - 16 - v >= -2]; return min(ds) if ds else 9999
DP = np.array([dp(v) for v in x]); DPP = np.array([dpp(v) for v in x])
ctx = {"goomba 20-50 (gnd)": gnd & (gd >= 20) & (gd < 50), "goomba 50-100 (gnd)": gnd & (gd >= 50) & (gd < 100),
       "pit 15-41 (gnd)": gnd & (DP >= 15) & (DP <= 41), "pit 42-90 (any)": (DP >= 42) & (DP <= 90),
       "pipe 35-55 (gnd)": gnd & (DPP >= 35) & (DPP <= 55), "pipe 56-100 (any)": (DPP >= 56) & (DPP <= 100),
       "flat gnd (none near)": gnd & (gd > 150) & (DP > 150) & (DPP > 150), "air (h 5-30)": (h >= 5) & (h <= 30)}
units = [375, 376, 374, 448, 416, 362]
print("context                 n   | " + " ".join(f"u{u}" for u in units))
for k, m in ctx.items():
    print(f"{k:22s} {m.sum():5d} | " + " ".join(f"{H[m, u].mean():5.2f}" for u in units))
