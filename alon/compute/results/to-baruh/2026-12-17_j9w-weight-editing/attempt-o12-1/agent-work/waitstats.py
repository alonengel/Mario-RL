import numpy as np, sys
sys.path.insert(0, "work")
from common import *
call = sys.argv[1]; lo, hi = int(sys.argv[2]), int(sys.argv[3])
t, r = load_trace(call)
ep, x, q, a, rnd = t["episode"], t["x_before"], t["q"], t["action"], t["random"]
w = dict(np.load(f"log/calls/{call}/weights.npz"))
F = np.load(f"work/F_{call}.npy"); ok = np.load(f"work/ok_{call}.npy")
Q, H = head(w, F)
S = H[:, [322, 349, 432, 379, 367]].sum(1)
for e in [int(v) for v in sys.argv[4].split(",")]:
    m = (ep == e) & (x >= lo) & (x <= hi) & (q.max(1) < 10) & ok
    g = m & ~rnd
    print(f"ep {e}: n={m.sum()} greedy:", " ".join(f"{n}={k}" for n, k in zip(NAMES, np.bincount(a[g], minlength=12)) if k),
          f"| S med {np.median(S[m]):.0f} | RA-RB med {np.median(Q[m,2]-Q[m,3]):.2f} RA-R med {np.median(Q[m,2]-Q[m,1]):.2f} RA-RAB med {np.median(Q[m,2]-Q[m,4]):.2f}")
