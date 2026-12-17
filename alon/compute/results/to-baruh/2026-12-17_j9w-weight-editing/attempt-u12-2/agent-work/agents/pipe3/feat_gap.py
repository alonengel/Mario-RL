"""Gap-only (x 640..721) conv-feature contrast: RISE (sg 1..3, rising, h 4..50) vs FALL (h 4..50 falling) vs GND.
Also lists, per hidden unit, mean activation in the three gap sets and in the whole trace."""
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
h, phase, sg = ph["h"], ph["phase"], ph["since_ground"]
gap = (x >= 640) & (x <= 721) & exact & np.isfinite(h)
RISE = gap & (phase == 1) & (sg >= 1) & (sg <= 3) & (h >= 4) & (h <= 50)
FALL = gap & (phase == 2) & (h >= 4) & (h <= 50)
GND = gap & (h < 4)
print("gap sets: RISE", RISE.sum(), "FALL", FALL.sum(), "GND", GND.sum())
mR, mF, mG = F[RISE].mean(0), F[FALL].mean(0), F[GND].mean(0)
sR = F[RISE].std(0)
score = mR - np.maximum(mF, mG)
order = np.argsort(-score)
print(" feat  (ch,r,c)   RISE(sd)      FALL   GND   | frac>0: RISE FALL GND  all")
for f in order[:30]:
    c, r, cc = f // 49, (f % 49) // 7, f % 7
    print(f" {f:4d} ({c:2d},{r},{cc})  {mR[f]:5.2f}({sR[f]:4.2f})  {mF[f]:5.2f} {mG[f]:5.2f}  |  {(F[RISE, f] > 0).mean():.2f} {(F[FALL, f] > 0).mean():.2f} {(F[GND, f] > 0).mean():.2f} {(F[exact, f] > 0).mean():.2f}")
print("\nhidden units: RISE vs FALL vs GND (gap)")
hR, hF, hG, hA = H[RISE].mean(0), H[FALL].mean(0), H[GND].mean(0), H.mean(0)
sc = hR - np.maximum(hF, hG)
for u in np.argsort(-sc)[:15]:
    print(f"  unit {u:3d}: RISE {hR[u]:6.2f} FALL {hF[u]:6.2f} GND {hG[u]:6.2f} all {hA[u]:6.2f} fracR {(H[RISE, u] > 0).mean():.2f} fracF {(H[FALL, u] > 0).mean():.2f} fracG {(H[GND, u] > 0).mean():.2f} fracAll {(H[:, u] > 0).mean():.2f}")
