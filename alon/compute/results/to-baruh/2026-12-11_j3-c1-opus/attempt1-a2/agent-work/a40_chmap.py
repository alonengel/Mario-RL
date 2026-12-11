import numpy as np, sys
ch, r = int(sys.argv[1]), int(sys.argv[2]); lo, hi, step = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
Fs, Xs = [], []
for call in ("000", "001", "002", "003"):
    t = dict(np.load(f"log/calls/{call}/trace.npz")); z = np.load(f"work/feats_{call}.npz")
    idx = z["idx"]; Fs.append(z["F"].astype(np.float32).reshape(-1, 64, 7, 7)[:, ch, r, :]); Xs.append(t["x_before"][idx])
V = np.concatenate(Fs); x = np.concatenate(Xs)
print(f"ch{ch} row{r}: mean per x bin, cols 0..6")
for b in range(lo, hi, step):
    m = (x >= b) & (x < b + step)
    if m.sum(): print(f"  {b:5d} n{m.sum():4d}: " + " ".join(f"{v:4.2f}" for v in V[m].mean(0)))
