import numpy as np, sys
sys.path.insert(0, "work")
from common import *
call = sys.argv[1]; e = int(sys.argv[2]); lo, hi = int(sys.argv[3]), int(sys.argv[4])
t, r = load_trace(call)
w0 = dict(np.load(f"log/calls/{call}/weights.npz"))
F = np.load(f"work/F_{call}.npy"); ok = np.load(f"work/ok_{call}.npy")
Q0, H0 = head(w0, F)
ep, x, a, rnd, st = t["episode"], t["x_before"], t["action"], t["random"], t["step"]
idx = np.flatnonzero((ep == e) & (st >= lo) & (st <= hi))
act = (H0[idx] > 0.5).any(0)
units = np.flatnonzero(act)
units = units[np.argsort(-H0[idx][:, units].mean(0))][:20]
print("step    x   act  maxQ | " + " ".join(f"{u:5d}" for u in units))
for i in idx:
    print(f"{st[i]:4d} {x[i]:4d} {NAMES[a[i]]:4s}{'*' if rnd[i] else ' '} {Q0[i].max():6.1f} | " + " ".join(f"{H0[i, u]:5.1f}" for u in units))
