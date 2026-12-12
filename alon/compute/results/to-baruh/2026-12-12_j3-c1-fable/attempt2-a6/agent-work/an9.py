import numpy as np, sys
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = sys.argv[1] if len(sys.argv) > 1 else "000"
t = np.load(f"log/calls/{call}/trace.npz"); z = np.load(f"work/feats_{call}.npz")
f = z["f"].reshape(-1, 64, 7, 7); valid = z["valid"]
x = t["x_before"].astype(float)
chans = [int(c) for c in sys.argv[2].split(",")] if len(sys.argv) > 2 else [40, 43]
bins = np.arange(-40, 124, 6)
for name, a in (("pit1", 1104), ("pit2", 1376)):
    D = a - x
    print(name, "D bins (lower edges):")
    print("          " + " ".join(f"{b:5d}" for b in bins[:-1]))
    k = np.digitize(D, bins) - 1
    for ch in chans:
        for c in (3, 4, 5, 6):
            row = []
            for b in range(len(bins)-1):
                m = valid & (k == b)
                row.append(f[m, ch, 6, c].mean() if m.any() else np.nan)
            print(f" ch{ch:2d} c{c}  " + " ".join(f"{v:5.2f}" for v in row))
    print("   n      " + " ".join(f"{(valid & (k == b)).sum():5d}" for b in range(len(bins)-1)))
