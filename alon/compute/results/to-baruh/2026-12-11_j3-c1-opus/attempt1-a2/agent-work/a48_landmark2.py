import numpy as np, sys
lo, hi = int(sys.argv[1]), int(sys.argv[2])
Fs, Xs = [], []
for call in ("000", "001", "002", "003", "004"):
    t = dict(np.load(f"log/calls/{call}/trace.npz")); z = np.load(f"work/feats_{call}.npz")
    idx = z["idx"]; Fs.append(z["F"].astype(np.float32)); Xs.append(t["x_before"][idx])
Fe = np.concatenate(Fs); x = np.concatenate(Xs)
zone = (x >= lo) & (x <= hi)
out = (x < lo - 25) | (x > hi + 25)
fz = (Fe[zone] > 0.15).mean(0)
fo = (Fe[out] > 0.15).mean(0)
mz = Fe[zone].mean(0)
po = np.percentile(Fe[out], 99.5, axis=0)
score = fz - 30 * fo
o = np.argsort(score)[::-1]
print("zone n", zone.sum(), "out n", out.sum())
for f in o[:12]:
    print(f"  ch{f//49:2d} r{(f%49)//7} c{f%7}: zone frac>0.15 {fz[f]:.2f} mean {mz[f]:.2f} | outside frac>0.15 {fo[f]*100:.2f}% p99.5 {po[f]:.2f}")
