import numpy as np
Fs, Ks = [], []
for call in ("000", "001", "002", "003", "004"):
    t = dict(np.load(f"log/calls/{call}/trace.npz")); z = np.load(f"work/feats_{call}.npz")
    idx = z["idx"]; Fs.append(z["F"].astype(np.float32)); Ks.append(np.load(f"work/koopa_{call}.npy")[idx])
Fe = np.concatenate(Fs); K = np.concatenate(Ks)
none = np.isnan(K)
base99 = np.percentile(Fe[none], 99.5, axis=0)
for lo, hi in ((44, 52), (52, 58), (58, 64), (64, 70), (70, 76), (76, 82)):
    m = (K >= lo) & (K < hi)
    mm = Fe[m].mean(0); fr = (Fe[m] > 0.15).mean(0)
    sel = mm - base99
    o = np.argsort(sel)[::-1][:5]
    print(f"K in [{lo},{hi}) n={m.sum()}: " + ", ".join(f"ch{f//49} r{(f%49)//7} c{f%7} mean {mm[f]:.2f} fr {fr[f]:.2f} (bg p99.5 {base99[f]:.2f})" for f in o))
