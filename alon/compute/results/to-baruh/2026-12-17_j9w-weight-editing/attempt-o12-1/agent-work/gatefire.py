import numpy as np, sys
sys.path.insert(0, "work")
from common import *

w = dict(np.load(sys.argv[1]))
w0 = dict(np.load("base.npz"))
for call in ("000", "001", "002"):
    t, r = load_trace(call)
    F = np.load(f"work/F_{call}.npy")
    ok = np.load(f"work/ok_{call}.npy")
    Q0, _ = head(w0, F)
    _, H = head(w, F)
    g = H[:, 0]
    hi = ok & (Q0.max(1) >= 15)
    lo = ok & (Q0.max(1) < 5)
    x = t["x_before"]
    print(f"call {call}: gate>0 in {np.mean(g[hi] > 0):.1%} of normal states (max {g[hi].max():.2f}); in {np.mean(g[lo] > 0):.1%} of blocked states (median {np.median(g[lo]):.2f});"
          f" x of normal states with gate>0: {np.histogram(x[hi & (g > 0)], bins=[0, 400, 600, 760, 920, 3200])[0]}")
