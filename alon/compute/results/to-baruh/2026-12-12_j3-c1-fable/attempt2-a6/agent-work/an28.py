import numpy as np, sys
sys.path.insert(0, "work")
from goomba_det import goomba_cols
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = "002"
t = np.load(f"log/calls/{call}/trace.npz"); zf = np.load(f"work/feats_{call}.npz")
f = zf["f"].reshape(-1, 64, 7, 7); valid = zf["valid"]; P = t["picture"]
gc = [goomba_cols(p) for p in P]
bins = np.arange(-6, 42, 4)
best = []
for row in (6, 5):
    prof = np.zeros((64, len(bins) - 1)); cnt = np.zeros(len(bins) - 1)
    base = np.zeros(64); nb = 0
    for c in range(2, 7):
        A = f[:, :, row, c]
        for i in np.flatnonzero(valid):
            g = [v - 8 * c for v in gc[i] if -10 <= v - 8 * c <= 46]
            if len(g) == 0:
                if not gc[i]: base += A[i]; nb += 1
            elif len(g) == 1 and bins[0] <= g[0] < bins[-1]:
                k = np.digitize(g[0], bins) - 1
                prof[:, k] += A[i]; cnt[k] += 1
    prof /= np.maximum(cnt, 1); base /= nb
    print("row", row, "counts per rel-bin", cnt.astype(int), "bins", bins[:-1])
    score = prof.max(1) - 3 * base
    for ch in np.argsort(-score)[:8]:
        print(f"  ch{ch:2d} base {base[ch]:.3f} profile {prof[ch]}")
