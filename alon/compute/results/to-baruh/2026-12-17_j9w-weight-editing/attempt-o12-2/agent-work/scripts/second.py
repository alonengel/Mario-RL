"""When greedy action A is chosen (non-still), which action is second best and by how much?
python second.py CALLDIR ACTION"""
import sys
from collections import Counter

import numpy as np

S = ["0", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "D", "U"]
d, a = sys.argv[1], int(sys.argv[2])
t = np.load(f"{d}/trace.npz")
ep, xb, q, act, rnd = t["episode"], t["x_before"], t["q"], t["action"], t["random"]
still = np.r_[False, (ep[1:] == ep[:-1]) & (xb[1:] == xb[:-1])]
m = (act == a) & ~rnd & ~still
qq = q[m].copy()
qq[:, a] = -1e9
sec = qq.argmax(1)
mg = q[m, a] - qq.max(1)
print(f"{S[a]} chosen (non-still): {m.sum()}")
c = Counter(S[s] for s in sec)
for k, v in c.most_common():
    sel = np.array([S[s] == k for s in sec])
    print(f"  second {k:4s}: {v:4d}  margin median {np.median(mg[sel]):.2f}  frac<0.5 {np.mean(mg[sel] < 0.5):.0%}")
