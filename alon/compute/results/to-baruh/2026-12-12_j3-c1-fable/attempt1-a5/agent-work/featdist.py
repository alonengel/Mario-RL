"""Distribution of chosen conv features vs. pipe left-edge column, per frame (any pipe at that column).
python work/featdist.py CALL "ch,r,c ch,r,c ..." """
import sys
import numpy as np
call = sys.argv[1]
feats = [tuple(int(v) for v in s.split(",")) for s in sys.argv[2].split()]
t = np.load(f"log/calls/{call}/trace.npz")
Fz = np.load(f"work/feat_{call}.npz")
F4 = Fz["feat"].reshape(-1, 64, 7, 7)
valid = Fz["valid"]
PL = np.load(f"work/pipe_{call}.npz")["left"]
P = np.load(f"work/pos_{call}.npz")
xb = t["x_before"]; q = t["q"]; dq = q[:, 1] - q[:, 0]
zone = (xb >= 330) & (xb <= 1010)
for (ch, r, c) in feats:
    a = F4[:, ch, r, c].astype(np.float32)
    print(f"ch{ch}[{r},{c}]: active (>0.05) on {(a[valid] > 0.05).sum()} frames; of those outside x 330..1010: {((a > 0.05) & valid & ~zone).sum()}")
    print("   pipe left col:   n   frac>0.05   q10   q50   q90   max | native dq: frac>0, q50, q90 | mario row q50")
    for l0 in range(12, 44, 2):
        m = valid & zone & ((PL >= l0) & (PL < l0 + 2)).any(1)
        if m.sum() < 5:
            continue
        v = a[m]
        print(f"   {l0:2d}-{l0 + 1:2d}        {m.sum():4d}     {(v > 0.05).mean():.2f}     {np.quantile(v, .1):.2f}  {np.quantile(v, .5):.2f}  {np.quantile(v, .9):.2f}  {v.max():.2f} |"
              f"   {(dq[m] > 0).mean():.2f}  {np.quantile(dq[m], .5):5.2f} {np.quantile(dq[m], .9):5.2f} | {int(np.median(P['row'][m]))}")
