"""Check the call-0 panorama (jump-phase) coverage in the pit region; print a coarse ascii of rows 60-84."""
import numpy as np
med = np.load("work/analysis/jump-phase/pano_med.npy")
iqr = np.load("work/analysis/jump-phase/pano_iqr.npy")
z = np.load("work/analysis/jump-phase/pano.npz")
cnt = z["cnt"]
print("pano_med", med.shape, "nan frac in 900-1300 rows 12-83:", np.isnan(med[12:, 900:1300]).mean())
print("samples per level x (row 40) at 950..1250 step 25:", [int(cnt[40, x]) for x in range(950, 1260, 25)])
for r in range(40, 84, 2):
    print(f"row {r:2d} ", "".join("." if abs(v - 137) < 8 else ("#" if v < 120 else "o") for v in med[r, 950:1250:3]))
for x0 in range(1090, 1150, 3):
    print(x0, int(med[72, x0]), int(med[76, x0]), int(med[80, x0]))
