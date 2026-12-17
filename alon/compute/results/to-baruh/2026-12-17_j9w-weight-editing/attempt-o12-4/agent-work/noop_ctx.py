"""Ground NOOPs in step 3 (call 004): where, and did the game survive the next 30 decisions?"""
import json
import numpy as np

t = np.load("log/calls/004/trace.npz")
a = np.load("work/air_004.npz")
res = json.load(open("log/calls/004/result.json"))
ep, st, xb, act, rnd, q = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["q"]
same = np.r_[False, ep[1:] == ep[:-1]]
sadp = np.r_[99, a["sad"][:-1]]
air = (a["sad"] < 8.5) & (sadp < 8.5) & same
m = (act == 0) & ~rnd & ~air & (q.max(1) >= 20)
surv, die = [], []
for i in np.flatnonzero(m):
    L = res["episodes"][ep[i]]["length"]
    (die if L - st[i] <= 8 else surv).append(xb[i])
print("ground NOOPs: %d; followed by death within 8 decisions: %d at x %s" % (m.sum(), len(die), sorted(die)))
h = np.histogram(surv, bins=[0, 300, 600, 700, 900, 1100, 1300, 1500, 1700])
print("survived NOOPs by x:", dict(zip(h[1][:-1].astype(int).tolist(), h[0].tolist())))
