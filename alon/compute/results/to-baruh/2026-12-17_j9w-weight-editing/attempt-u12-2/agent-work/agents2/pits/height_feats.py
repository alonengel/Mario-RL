"""How do candidate ground/air conv features depend on Mario's feet row (tracker) in the region x 960-1440?"""
from pathlib import Path

import numpy as np

from common import feats

HERE = Path(__file__).resolve().parent
D = np.load(HERE / "data.npz")
Fs = {c: feats(c)[0] for c in (0, 1, 2)}
F = np.stack([Fs[c][i] for c, i in zip(D["call"], D["tidx"])])
x, feet = D["x"], D["feet"]
ahead = np.where(x < 1140, 1104 - x, 1376 - x)
reg = (x >= 960) & (x <= 1440) & np.isfinite(feet) & (ahead > -12) & (ahead <= 60)
FE = [1213, 2788, 136, 1214, 3131, 2782, 430, 2292, 1999, 319, 2377]
bands = [(72, 74), (71, 72), (69, 71), (66, 69), (62, 66), (56, 62), (48, 56), (30, 48)]
print("feet band     n  | " + " ".join(f"{f:6d}" for f in FE))
for lo, hi in bands:
    m = reg & (feet >= lo) & (feet < hi)
    if m.sum():
        print(f"[{lo},{hi})  {m.sum():4d} | " + " ".join(f"{np.median(F[m, f]):6.2f}" for f in FE))
print("(medians); p90 per band:")
for lo, hi in bands:
    m = reg & (feet >= lo) & (feet < hi)
    if m.sum():
        print(f"[{lo},{hi})  {m.sum():4d} | " + " ".join(f"{np.percentile(F[m, f], 90):6.2f}" for f in FE))
print("p10 per band:")
for lo, hi in bands:
    m = reg & (feet >= lo) & (feet < hi)
    if m.sum():
        print(f"[{lo},{hi})  {m.sum():4d} | " + " ".join(f"{np.percentile(F[m, f], 10):6.2f}" for f in FE))
