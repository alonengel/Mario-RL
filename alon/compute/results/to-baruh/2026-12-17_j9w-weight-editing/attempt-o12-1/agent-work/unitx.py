import numpy as np, sys
sys.path.insert(0, "work")
from common import *
np.set_printoptions(precision=1, suppress=True, linewidth=220)
call = sys.argv[1]
units = [int(u) for u in sys.argv[2].split(",")]
t, r = load_trace(call)
w = dict(np.load(f"log/calls/{call}/weights.npz"))
F = np.load(f"work/F_{call}.npy"); ok = np.load(f"work/ok_{call}.npy")
Q, H = head(w, F)
x = t["x_before"]
print("x-bin   rows  " + " ".join(f"{u:>6d}" for u in units) + "   (mean activation; frac active)")
for lo in range(0, 3200, 50):
    m = ok & (x >= lo) & (x < lo + 50)
    if m.sum() < 3: continue
    print(f"{lo:4d} {m.sum():6d}  " + " ".join(f"{H[m, u].mean():6.1f}" for u in units) + "   " + " ".join(f"{(H[m, u] > 0).mean():.2f}" for u in units))
