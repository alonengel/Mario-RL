"""Mean hidden activation by decisions-since-jump-start, for jumps where A stays held.
A jump start = greedy or random A action right after a non-A action (same episode).
python jumpphase.py CALLDIR [K]"""
import sys

import numpy as np

np.set_printoptions(precision=1, suppress=True, linewidth=220)
HAS_A = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
d = sys.argv[1]
K = int(sys.argv[2]) if len(sys.argv) > 2 else 14
t = np.load(f"{d}/trace.npz")
ep, act, H = t["episode"], t["action"], t["hidden"].astype(np.float32)
xb = t["x_before"]
n = len(ep)
starts = [i for i in range(1, n - K) if ep[i] == ep[i - 1] and HAS_A[act[i]] and not HAS_A[act[i - 1]]]
# keep jumps where A is held for >= K decisions and x keeps increasing (moving right, not blocked)
good = []
for s in starts:
    seg = range(s, s + K)
    if all(ep[j] == ep[s] for j in seg) and all(HAS_A[act[j]] for j in seg):
        dx = np.diff(xb[s:s + K + 1])
        if (dx >= 3).all():
            good.append(s)
print(f"jump starts: {len(starts)}; held >= {K} decisions while moving right: {len(good)}")
M = np.stack([H[[s + k for s in good]].mean(0) for k in range(K)])  # K x 512
alive = np.flatnonzero(H.max(0) > 0)
# units with the biggest change across phase
span = M[:, alive].max(0) - M[:, alive].min(0)
o = alive[np.argsort(-span)][:30]
print("phase:     " + " ".join(f"{k:5d}" for k in range(K)))
for h in o:
    print(f"h{h:3d}      " + " ".join(f"{v:5.1f}" for v in M[:, h]))
