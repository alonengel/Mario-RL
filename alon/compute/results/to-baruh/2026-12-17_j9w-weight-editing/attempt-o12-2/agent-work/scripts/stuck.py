"""Where does Mario stand still, and what does he press there?  python stuck.py CALLDIR"""
import sys
from collections import Counter, defaultdict

import numpy as np

S = ["0", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "D", "U"]
d = sys.argv[1]
t = np.load(f"{d}/trace.npz")
ep, xb, act, rnd = t["episode"], t["x_before"], t["action"], t["random"]
n = len(ep)
same_prev = np.zeros(n, bool)
same_prev[1:] = (ep[1:] == ep[:-1]) & (xb[1:] == xb[:-1])
spots = defaultdict(Counter)
eps = defaultdict(set)
for i in np.flatnonzero(same_prev & ~rnd):
    b = int(xb[i]) // 10 * 10
    spots[b][S[act[i]]] += 1
    eps[b].add(int(ep[i]))
for b in sorted(spots):
    c = spots[b]
    tot = sum(c.values())
    if tot < 10:
        continue
    print(f"x {b:4d}-{b + 9:4d}: {tot:5d} still decisions in eps {sorted(eps[b])}: " + " ".join(f"{k}:{v}" for k, v in c.most_common(7)))
