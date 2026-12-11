import numpy as np
Fs, Ks, Xs = [], [], []
for call in ("001", "002", "003", "004"):
    t = dict(np.load(f"log/calls/{call}/trace.npz")); z = np.load(f"work/feats_{call}.npz")
    idx = z["idx"]; Fs.append(z["F"].astype(np.float32)); Ks.append(np.load(f"work/koopa_{call}.npy")[idx]); Xs.append(t["x_before"][idx])
Fe = np.concatenate(Fs); K = np.concatenate(Ks); x = np.concatenate(Xs)
reg = (x >= 1590) & (x <= 1680)
near = reg & (K >= 50) & (K <= 62)     # Koopa 7-19 cols ahead of Mario's right edge (~43)
farr = reg & ((K > 66) | np.isnan(K))
print("near", near.sum(), "far/none", farr.sum())
mn, mf = Fe[near].mean(0), Fe[farr].mean(0)
fn, ff = (Fe[near] > 0.1).mean(0), (Fe[farr] > 0.1).mean(0)
sep = fn - ff
o = np.argsort(sep)[::-1][:12]
for f in o:
    print(f"  ch{f//49:2d} r{(f%49)//7} c{f%7}: near frac>0.1 {fn[f]:.2f} mean {mn[f]:.2f} | far frac {ff[f]:.2f} mean {mf[f]:.2f}")
