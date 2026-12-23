import sys, numpy as np
sys.path.insert(0, "work")
from util import *
t = load_trace(0)
loc = np.load("work/loc000.npy")
ep, x, st, act = t["episode"], t["x_before"], t["step"], t["action"]
h = (72 - loc[:, 0]) * 240 / 84
A = np.isin(act, (2, 4, 5, 7, 9))
for e in range(30):
    m = np.flatnonzero(ep == e)
    # decisions where A goes from released to pressed (a jump can start there if Mario stands on something)
    starts = [i for j, i in enumerate(m) if A[i] and (j == 0 or not A[m[j - 1]]) and 120 < x[i] < 330]
    out = "PASSED" if x[m].max() > 340 else f"died at {x[m].max()}"
    desc = []
    for i in starts:
        j = np.flatnonzero(m == i)[0]
        hs = h[m[j:j + 14]].round().astype(int).tolist()
        xs = x[m[j:j + 14]].tolist()
        desc.append(f"A-press at x={x[i]} heights {hs} xs {xs}")
    print(f"ep {e:2d} {out:12s} " + (" || ".join(desc) if desc else "no new A press between x=120 and 330"))
