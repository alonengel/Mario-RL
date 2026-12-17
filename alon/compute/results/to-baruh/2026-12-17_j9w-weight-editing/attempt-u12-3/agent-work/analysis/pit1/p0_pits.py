"""Locate pits (ground missing) in the call-0 panorama: level x where rows 74-82 are sky (137 +- 6)."""
import numpy as np

med = np.load("work/analysis/jump-phase/pano_med.npy")
z = np.load("work/analysis/jump-phase/pano.npz")
cnt = z["cnt"]
sky = (np.abs(med[74:83] - 137) <= 6).all(0) & (cnt[78] > 0)
xs = np.flatnonzero(sky)
runs = np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1)
for r in runs:
    if len(r) >= 8:
        print(f"pit (sky in rows 74-82): level x {r[0]}..{r[-1]} ({len(r)} px); samples at row 78: {int(cnt[78, r[0]])}")
seen = np.flatnonzero(cnt[78] > 0)
print("panorama covers level x", seen.min(), "..", seen.max())
