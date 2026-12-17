import numpy as np, sys
sys.path.insert(0, "work")
from common import *
call = sys.argv[1]
t, r = load_trace(call)
w0 = dict(np.load(f"log/calls/{call}/weights.npz"))
F = np.load(f"work/F_{call}.npy"); ok = np.load(f"work/ok_{call}.npy")
Q0, H0 = head(w0, F)
S = H0[:, [322, 349, 432, 379, 367]].sum(1); x = t["x_before"]; mq = Q0.max(1)
for lo, hi in [(0, 400), (400, 450), (450, 600), (600, 760), (760, 800), (800, 920), (920, 1300), (1300, 3200)]:
    m = ok & (x >= lo) & (x < hi)
    if m.sum() == 0: continue
    hq = m & (mq >= 15)
    print(f"x {lo:4d}-{hi:4d}: n={m.sum():5d} S pct50/90/99/max = {np.percentile(S[m], [50, 90, 99]).round(1)} {S[m].max():.1f} | hiQ n={hq.sum()} S>20: {(S[hq] > 20).sum()}")
