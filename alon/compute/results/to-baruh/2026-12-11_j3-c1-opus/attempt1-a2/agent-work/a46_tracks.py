# find (channel,row) whose active column moves steadily right-to-left over x in [lo,hi] (an object track), and is quiet elsewhere
import numpy as np, sys
lo, hi = int(sys.argv[1]), int(sys.argv[2])
Fs, Xs = [], []
for call in ("000", "001", "002", "003", "004"):
    t = dict(np.load(f"log/calls/{call}/trace.npz")); z = np.load(f"work/feats_{call}.npz")
    idx = z["idx"]; Fs.append(z["F"].astype(np.float32).reshape(-1, 64, 7, 7)); Xs.append(t["x_before"][idx])
F4 = np.concatenate(Fs); x = np.concatenate(Xs)
zone = (x >= lo) & (x <= hi); out = (x < lo - 80) | (x > hi + 80)
res = []
for ch in range(64):
    for r in range(7):
        V = F4[:, ch, r, :]
        tot = V.sum(1)
        zon = tot[zone]
        if (zon > 0.1).mean() < 0.5: continue
        if np.percentile(tot[out], 99) > np.median(zon): continue
        com = (V[zone] * np.arange(7)).sum(1) / np.maximum(zon, 1e-6)
        c = np.corrcoef(x[zone], com)[0, 1]
        res.append((c, ch, r, np.median(zon), np.percentile(tot[out], 99.5)))
res.sort()
for c, ch, r, mz, po in res[:10]:
    print(f"ch{ch} r{r}: corr(x, column) {c:+.2f}, zone median sum {mz:.2f}, outside p99.5 {po:.2f}")
