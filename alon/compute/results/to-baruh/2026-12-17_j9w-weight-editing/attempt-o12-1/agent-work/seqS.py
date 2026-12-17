import numpy as np, sys
sys.path.insert(0, "work")
from common import *
call = sys.argv[1]; e = int(sys.argv[2]); lo, hi = int(sys.argv[3]), int(sys.argv[4])
path = sys.argv[5] if len(sys.argv) > 5 else None
t, r = load_trace(call)
w0 = dict(np.load(f"log/calls/{call}/weights.npz"))
F = np.load(f"work/F_{call}.npy"); ok = np.load(f"work/ok_{call}.npy")
Q0, H0 = head(w0, F)
if path: Q1, _ = head(dict(np.load(path)), F)
ep, x, a, rnd, st = t["episode"], t["x_before"], t["action"], t["random"], t["step"]
S = H0[:, [322, 349, 432, 379, 367]].sum(1)
for i in np.flatnonzero((ep == e) & (st >= lo) & (st <= hi)):
    q = Q0[i]
    s = f"{st[i]:4d} x={x[i]:4d} {NAMES[a[i]]:4s}{'*' if rnd[i] else ' '} S={S[i]:5.1f} maxQ={q.max():6.2f} RAB-RB={q[4]-q[3]:6.2f} RA-RB={q[2]-q[3]:6.2f} RAB-RA={q[4]-q[2]:6.2f}"
    if path: s += f"  new={NAMES[Q1[i].argmax()]}"
    print(s)
