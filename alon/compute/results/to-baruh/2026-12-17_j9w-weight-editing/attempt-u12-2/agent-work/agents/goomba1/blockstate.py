"""goomba1: brightness of the ?-block (level x 256..272, rows 50-55) over time per game, to see whether it was bumped
(a used block stays dark; a '?' block cycles brightness). Prints mean pixel value per decision for x in [230, 330]."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "work" / "agents" / "goomba1"
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ep, step, x, pic = t["episode"], t["step"], t["x_before"], t["picture"].astype(np.float32)
L = np.load(OUT / "loc.npz")
cam = L["cam"]
PX = 256 / 84.0
for e in [0, 7, 8, 11, 16, 27, 29, 9, 13, 1, 2]:
    m = np.flatnonzero((ep == e) & (x >= 200) & (x <= 400) & (cam >= 0))
    vals = []
    for i in m:
        c0 = int(np.ceil((256 - cam[i]) / PX)); c1 = int(np.floor((272 - cam[i]) / PX))
        if c1 <= c0 or c0 < 0:
            continue
        vals.append(f"{x[i]}:{pic[i, 50:55, c0:c1].mean():.0f}")
    print(f"ep {e:2d}: " + " ".join(vals))
