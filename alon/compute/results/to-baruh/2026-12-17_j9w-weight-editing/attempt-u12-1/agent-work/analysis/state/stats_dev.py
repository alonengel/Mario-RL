"""Dev: histograms of detection results in a state table."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
z = dict(np.load(HERE / f"state_{call:03d}.npz"))
f = z["found"]
print("found", f.mean(), "n", len(f))
b = z["mario_row_bottom"]
h = np.bincount(b[f], minlength=84)
print("bottom row histogram (found):", {r: int(h[r]) for r in range(84) if h[r]})
dy = z["dy"]
still3 = f & (np.abs(np.nan_to_num(dy, nan=9)) == 0)
prevstill = np.zeros_like(still3)
prevstill[1:] = still3[:-1] & (z["episode"][1:] == z["episode"][:-1])
s2 = still3 & prevstill
h2 = np.bincount(b[s2], minlength=84)
print("bottom rows, still 2 decisions:", {r: int(h2[r]) for r in range(84) if h2[r]})
# where not found
nf = ~f
xb = z["x_before"]
print("not found by x bucket (100 px):")
for lo in range(0, 1900, 100):
    m = (xb >= lo) & (xb < lo + 100)
    if m.sum():
        print(f"  x {lo:4d}-{lo+99}: rows {m.sum():5d} not found {nf[m].sum():5d} ({nf[m].mean():.2f})")
print("not found, top (episode, x_before, count):")
keys, cnt = np.unique(np.stack([z["episode"][nf], xb[nf]], 1), axis=0, return_counts=True)
o = np.argsort(-cnt)[:25]
for k in o:
    print("  ", keys[k], cnt[k])
print("mass percentiles found:", np.percentile(z["mario_mass"][f], [1, 5, 25, 50]))
print("mass percentiles not found:", np.percentile(z["mario_mass"][nf], [50, 75, 90, 99]))
print("screen x percentiles:", np.percentile(z["mario_screen_x"], [0, 1, 5, 50, 95, 99, 100]))
print("exact_bg mean", z["exact_bg"].mean(), "frames with exact_bg<1:", (z["exact_bg"] < 1).sum())
