"""Conv features (64 ch x 7 x 7) that separate 'rising just after takeoff' from 'descending' / 'on ground' / 'elsewhere'.
Uses the cached features (exact rows only). Sets (all x unless noted):
  RISE: phase rise, since_ground 1..3, h 4..50  (first decisions of a jump, Mario low)
  FALL: phase fall, h 4..50                      (end of a jump, Mario low, coming down)
  GND : h < 4                                    (standing/running)
Prints, for the top features, mean value in each set, overall activity, and the (channel,row,col)."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ph = np.load(ROOT / "work" / "agents" / "pipe3" / "phases.npz")
fz = np.load(ROOT / "work" / "cache" / "feat000.npz")
F = fz["feat"].astype(np.float32)
exact = fz["exact"]
x = t["x_before"]
h, phase, sg = ph["h"], ph["phase"], ph["since_ground"]
ok = exact & np.isfinite(h)
RISE = ok & (phase == 1) & (sg >= 1) & (sg <= 3) & (h >= 4) & (h <= 50)
FALL = ok & (phase == 2) & (h >= 4) & (h <= 50)
GND = ok & (h < 4)
REST = exact & ~RISE
gap = (x >= 640) & (x <= 721)
print("RISE", RISE.sum(), "(gap", (RISE & gap).sum(), ") FALL", FALL.sum(), "(gap", (FALL & gap).sum(), ") GND", GND.sum())
mR, mF, mG, mA = F[RISE].mean(0), F[FALL].mean(0), F[GND].mean(0), F[exact].mean(0)
mRg, mFg, mGg = F[RISE & gap].mean(0), F[FALL & gap].mean(0), F[GND & gap].mean(0)
score = mR - np.maximum(mF, mG)
order = np.argsort(-score)
print(" feat  (ch,r,c)   RISE   FALL   GND    all  | gap: RISE  FALL   GND | frac>0 all")
for f in order[:40]:
    c, r, cc = f // 49, (f % 49) // 7, f % 7
    print(f" {f:4d} ({c:2d},{r},{cc})  {mR[f]:5.2f}  {mF[f]:5.2f}  {mG[f]:5.2f}  {mA[f]:5.2f} |     {mRg[f]:5.2f} {mFg[f]:5.2f} {mGg[f]:5.2f} | {(F[exact, f] > 0).mean():.2f}")
np.savez(ROOT / "work" / "agents" / "pipe3" / "featsets.npz", RISE=RISE, FALL=FALL, GND=GND)
