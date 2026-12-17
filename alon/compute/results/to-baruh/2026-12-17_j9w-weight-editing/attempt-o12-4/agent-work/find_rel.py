import numpy as np

t = np.load("log/calls/002/trace.npz")
ep, st, xb, act, rnd = t["episode"], t["step"], t["x_before"], t["action"], t["random"]
for e in [1, 14, 15, 17, 18, 28]:
    idx = np.flatnonzero((ep == e) & (xb >= 719) & (xb <= 723))
    cand = [i for i in idx if rnd[i] and act[i] in (0, 1, 3, 6, 8, 10, 11)]
    if cand:
        print(e, st[cand[-1]])
