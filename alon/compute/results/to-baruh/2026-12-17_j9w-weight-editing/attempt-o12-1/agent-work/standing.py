import numpy as np, sys
sys.path.insert(0, "work")
from common import *
np.set_printoptions(precision=2, suppress=True, linewidth=200)
call = sys.argv[1]; path = sys.argv[2] if len(sys.argv) > 2 else None
t, r = load_trace(call)
w0 = dict(np.load(f"log/calls/{call}/weights.npz"))
F = np.load(f"work/F_{call}.npy"); ok = np.load(f"work/ok_{call}.npy")
Q, H = head(w0 if path is None else dict(np.load(path)), F)
Q0, H0 = head(w0, F)
ep, x = t["episode"], t["x_before"]
S = H0[:, [322, 349, 432, 379, 367]].sum(1)
same = np.r_[False, (ep[1:] == ep[:-1]) & (x[1:] == x[:-1])]
for name, xs in [("pipe1", (430, 440)), ("pipe2", (585, 600)), ("pipe3", (718, 723)), ("pipe4", (893, 899)), ("edge612", (610, 614)), ("edge812", (810, 814))]:
    m = ok & same & (x >= xs[0]) & (x <= xs[1]) & (Q0.max(1) < 6)
    if m.sum() == 0: print(name, "none"); continue
    d = lambda a, b: np.percentile(Q[m, a] - Q[m, b], [10, 50, 90])
    print(f"{name}: n={m.sum()} eps={len(set(ep[m]))} S med={np.median(S[m]):.0f}  RA-RB {d(2,3)}  RA-R {d(2,1)}  RA-RAB {d(2,4)}  RA-A {d(2,5)}  RA-LAB {d(2,9)} RA-up {d(2,11)}")
    print("     argmax:", " ".join(f"{n}={k}" for n, k in zip(NAMES, np.bincount(Q[m].argmax(1), minlength=12)) if k))
