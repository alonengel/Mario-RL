import numpy as np, sys
sys.path.insert(0, "work")
from common import *
call, e, xs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
t, r = load_trace(call)
w = dict(np.load(f"log/calls/{call}/weights.npz"))
F = np.load(f"work/F_{call}.npy"); ok = np.load(f"work/ok_{call}.npy")
Q, H = head(w, F)
ep, x, a, st = t["episode"], t["x_before"], t["action"], t["step"]
S = H[:, [322, 349, 432, 379, 367]].sum(1)
m = ok & (ep == e) & (x == xs)
d = Q[m, 2] - Q[m, 3]; d1 = Q[m, 2] - Q[m, 1]
print(f"ep {e} x={xs}: n={m.sum()} RA-RB pct 10/50/90 {np.percentile(d, [10, 50, 90]).round(2)}  RA-R {np.percentile(d1, [10, 50, 90]).round(2)}  S median {np.median(S[m]):.1f}")
print("actions:", " ".join(f"{n}={k}" for n, k in zip(NAMES, np.bincount(a[m], minlength=12)) if k))
