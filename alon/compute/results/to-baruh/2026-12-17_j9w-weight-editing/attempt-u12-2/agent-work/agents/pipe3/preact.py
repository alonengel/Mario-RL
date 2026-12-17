"""Pre-activations (feat @ W7.T + b7) of chosen units on chosen state sets, plus specific states.
Sets: TO = takeoff (sg 1..3, rising, h 4..50) in gap x 640..721; LD = last 2 decisions before landing (falling, h 4..30)
in gap; GR = ground in gap; AIRx = in the air elsewhere (x<600 or x>760); GRx = ground elsewhere."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ph = np.load(ROOT / "work" / "agents" / "pipe3" / "phases.npz")
fz = np.load(ROOT / "work" / "cache" / "feat000.npz")
F = fz["feat"].astype(np.float32)
w = dict(np.load(ROOT / "base.npz"))
W7, b7 = w["7.weight"], w["7.bias"]
x, ep, step = t["x_before"], t["episode"], t["step"]
h, hprev, sg = ph["h"], ph["hprev"], ph["since_ground"]
dh = h - hprev
units = [153, 189, 244, 230, 166, 234, 132, 447, 429, 15, 463, 322]
Z = F @ W7[units].T + b7[units]
gap = (x >= 640) & (x <= 721) & np.isfinite(h)
TO = gap & (sg >= 1) & (sg <= 3) & (dh > 3) & (h >= 4) & (h <= 50)
LD = gap & (dh < -3) & (h >= 4) & (h <= 30)
GR = gap & (h < 4)
far = ((x < 600) | (x > 760)) & np.isfinite(h)
AIRx = far & (h >= 4)
GRx = far & (h < 4)
print("unit:      " + " ".join(f"{u:>7d}" for u in units))
for name, m in (("TO", TO), ("LD", LD), ("GR", GR), ("AIRx", AIRx), ("GRx", GRx)):
    print(f"{name:5s} n={m.sum():4d} mean " + " ".join(f"{v:7.1f}" for v in Z[m].mean(0)))
    print(f"           p10  " + " ".join(f"{v:7.1f}" for v in np.percentile(Z[m], 10, axis=0)))
    print(f"           p90  " + " ".join(f"{v:7.1f}" for v in np.percentile(Z[m], 90, axis=0)))
np.save(ROOT / "work" / "agents" / "pipe3" / "Zsel.npy", Z)
