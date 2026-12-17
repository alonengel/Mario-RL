import numpy as np, sys
sys.path.insert(0, "work")
from common import *

HOLD = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
w = dict(np.load("base.npz"))
W9, b9 = w["9.weight"], w["9.bias"]
P, N = [], []   # early presses (RAB greedy after non-A), running states at similar x without press
for call in ("000", "001", "002"):
    t, r = load_trace(call)
    F = np.load(f"work/F_{call}.npy")
    ok = np.load(f"work/ok_{call}.npy")
    Q, H = head(w, F)
    ep, x, a, rnd = t["episode"], t["x_before"], t["action"], t["random"]
    prev = np.r_[0, a[:-1]]
    same = np.r_[False, ep[1:] == ep[:-1]]
    early = ok & same & (x >= 115) & (x <= 150) & ~rnd
    P.append(H[early & ~HOLD[prev] & (Q.argmax(1) == 4)])
    N.append(H[early & ~HOLD[prev] & (Q.argmax(1) == 3)])
P, N = np.concatenate(P), np.concatenate(N)
d = W9[4] - W9[3]
print("early RAB presses:", len(P), " early RB (no press):", len(N))
cp, cn = (P * d).mean(0), (N * d).mean(0)
print("mean Q[RAB]-Q[RB]: press", (P @ d).mean() + b9[4] - b9[3], " no-press", (N @ d).mean() + b9[4] - b9[3])
o = np.argsort(-(cp - cn))
print("units pushing RAB more in press states than in RB states (unit, contrib press, contrib no-press, act press, act no-press, W9 RAB-RB):")
for u in o[:12]:
    print(f"  u{u:3d} {cp[u]:6.2f} {cn[u]:6.2f}  act {P[:, u].mean():6.2f} {N[:, u].mean():6.2f}  d={d[u]:6.3f}")
o2 = np.argsort(-cp)
print("largest RAB-RB contributions in press states:")
for u in o2[:12]:
    print(f"  u{u:3d} {cp[u]:6.2f} {cn[u]:6.2f}  act {P[:, u].mean():6.2f} {N[:, u].mean():6.2f}  d={d[u]:6.3f}")
