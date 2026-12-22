"""Unit 487 and the other units in the places where Mario stands still against a wall. Calls 0-6."""
import numpy as np

from feat import labels
from lib import load

np.set_printoptions(linewidth=220, precision=2, suppress=True)
places = [("foot of pipe 1", 425, 436, 10), ("foot of pipe 2", 585, 596, 10), ("foot of pipe 3", 716, 724, 10), ("foot of pipe 4", 890, 900, 10),
          ("valley left", 2204, 2210, 10), ("valley right", 2222, 2228, 10), ("foot of stairs 2", 2350, 2356, 10), ("stairs 2, step 2", 2384, 2388, 8),
          ("foot of last pipe", 2846, 2852, 10), ("last stairs, step 2", 2912, 2916, 8), ("last stairs, step 1", 2892, 2900, 9), ("foot of stairs 1", 2125, 2132, 10)]
H, X, ROW, DX = [], [], [], []
for call in range(7):
    res, t = load(call)
    L = labels(t)
    x = t["x_before"]
    dx = np.zeros(len(x))
    dx[1:] = x[1:] - x[:-1]
    dx[t["step"] == 0] = 9
    H.append(t["hidden"]); X.append(x); ROW.append(L["row"]); DX.append(dx)
h, x, row, dx = (np.concatenate(v) for v in (H, X, ROW, DX))
non = (h > 0.05).sum(1)
still = np.abs(dx) <= 1
print("place | standing-still decisions | unit 487: percentiles [5, 25, 50, 75, 95] | units on (median count) | other units often on")
for name, lo, hi, r in places:
    m = (x >= lo) & (x <= hi) & (row == r) & still
    if m.sum() < 5:
        print(f"{name:22s} n={m.sum()}")
        continue
    a = h[m, 487]
    onr = (h[m] > 0.3).mean(0)
    others = [(int(u), round(float(onr[u]), 2), round(float(h[m, u].mean()), 1)) for u in np.argsort(-onr)[:6] if u != 487 and onr[u] > 0.15]
    print(f"{name:22s} n={m.sum():5d} | {np.percentile(a, [5, 25, 50, 75, 95])} | {np.median(non[m]):3.0f} | {others}")
