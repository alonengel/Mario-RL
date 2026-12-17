"""Show Q margins in stuck states for an edited network."""
import numpy as np, sys
sys.path.insert(0, "work")
from common import *
np.set_printoptions(precision=2, suppress=True, linewidth=220)
call, path = sys.argv[1], sys.argv[2]
t, r = load_trace(call)
w0 = dict(np.load(f"log/calls/{call}/weights.npz")); w1 = dict(np.load(path))
F = np.load(f"work/F_{call}.npy"); ok = np.load(f"work/ok_{call}.npy")
Q0, H0 = head(w0, F); Q1, H1 = head(w1, F)
x = t["x_before"]; low = Q0.max(1) < 15
S = H0[:, [322, 349, 432, 379, 367]].sum(1)
print("stuck signal S: mean in lowQ", S[ok & low].mean(), " in hiQ", S[ok & ~low].mean(), " pct hiQ with S>10:", (S[ok & ~low] > 10).mean())
for lo, hi in [(450, 600), (600, 700), (700, 760), (800, 920)]:
    m = ok & low & (x >= lo) & (x < hi)
    a1 = Q1[m].argmax(1)
    print(lo, hi, "new actions:", " ".join(f"{n}={k}" for n, k in zip(NAMES, np.bincount(a1, minlength=12)) if k))
    print("   mean Q new:", Q1[m].mean(0))
