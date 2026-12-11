import numpy as np
Fs, Es, Xs, Ft = [], [], [], []
for call in ("000", "001", "002", "003"):
    t = dict(np.load(f"log/calls/{call}/trace.npz")); z = np.load(f"work/feats_{call}.npz")
    idx = z["idx"]; Fs.append(z["F"].astype(np.float32)); Es.append(np.load(f"work/enemy_{call}.npy")[idx])
    Xs.append(t["x_before"][idx]); Ft.append(np.load(f"work/feet_{call}.npy")[idx])
Fe = np.concatenate(Fs).reshape(-1, 64, 7, 7); E = np.concatenate(Es); x = np.concatenate(Xs); feet = np.concatenate(Ft)
none = np.isnan(E) & (x > 150)
bins = [(48, 54), (54, 60), (60, 66), (66, 72), (72, 78), (78, 84)]
print("counts:", [int(((E >= lo) & (E < hi)).sum()) for lo, hi in bins], "none", int(none.sum()))
base = Fe[none].mean(0)
# for each bin, top features (row 4..6) with largest increase over 'none'
for lo, hi in bins:
    m = (E >= lo) & (E < hi)
    diff = Fe[m].mean(0) - base
    sd = Fe[none].std(0) + 0.05
    score = diff / sd
    score[:, :4, :] = 0  # only bottom rows
    flat = np.argsort(score.ravel())[::-1][:6]
    print(f"E in [{lo},{hi}): " + ", ".join(f"ch{f//49} r{(f%49)//7} c{f%7} (+{diff.ravel()[f]:.2f}, z{score.ravel()[f]:.1f})" for f in flat))
