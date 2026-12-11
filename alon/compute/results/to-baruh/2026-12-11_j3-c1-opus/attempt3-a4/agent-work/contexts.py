"""Pre-activations (before ReLU) of chosen units in labelled contexts of the baseline trace."""
import sys, numpy as np
sys.path.insert(0, "<packet>/work")
from contrib import load
W = dict(np.load("<packet>/base.npz"))
z = np.load("<packet>/work/feats_000.npz")
idx, Fm = z["idx"], z["feats"]
t = load("000")
bot = np.load("<packet>/work/bottom_000.npy")
units = [int(u) for u in sys.argv[1].split(",")]
pre = Fm @ W["7.weight"][units].T + W["7.bias"][units]
x = t["x_before"][idx]; a = t["action"][idx]; prev = t["prev"][idx]; nr = ~t["random"][idx].astype(bool)
g = bot[idx] >= 70
ctx = {
  "pit1 far ground x1000-1040": nr & g & (x >= 1000) & (x <= 1040),
  "pit1 early takeoffs x1020-1040": nr & g & (x >= 1020) & (x <= 1040) & (a == 1) & (prev == 0),
  "pit1 good ground x1045-1100": nr & g & (x >= 1045) & (x <= 1100),
  "pit2 ground x1300-1325": nr & g & (x >= 1300) & (x <= 1325),
  "pit2 takeoffs x1326-1340": nr & (x >= 1326) & (x <= 1340) & (a == 1) & (prev == 0),
  "goomba1 x240-265 presses": nr & (x >= 240) & (x <= 265) & (a == 1),
  "elsewhere (not 960-1150)": nr & ~((x >= 960) & (x <= 1150)),
}
print("context".ljust(34), " ".join(f"{u:>16d}" for u in units))
for k, m in ctx.items():
    cells = []
    for j in range(len(units)):
        v = pre[m, j]
        cells.append(f"{np.median(v):+6.2f} [{np.percentile(v,10):+5.1f}]" if m.sum() else "-")
    print(f"{k:34s}", " ".join(f"{c:>16s}" for c in cells), f" n={m.sum()}")
print("(median pre-activation [10th percentile])")
