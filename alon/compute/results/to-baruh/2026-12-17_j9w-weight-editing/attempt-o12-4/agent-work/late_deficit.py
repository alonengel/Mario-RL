"""Step-5 net: for games dying at x 1515..1530, R+A+B deficit and feature 2753 at x 1466..1515."""
import json
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
w = dict(np.load("work/step5.npz"))
t = np.load("log/calls/006/trace.npz")
res = json.load(open("log/calls/006/result.json"))
Fe = np.load("work/feats_006.npy")
ep, xb, act = t["episode"], t["x_before"], t["action"]
H = np.maximum(Fe @ w["7.weight"].T + w["7.bias"], 0)
q = H @ w["9.weight"].T + w["9.bias"]
for e in range(30):
    mx = res["episodes"][e]["max_x"]
    idx = np.flatnonzero((ep == e) & (xb >= 1466) & (xb <= 1515))
    if len(idx) == 0:
        continue
    tag = "DIED" if 1515 <= mx <= 1530 else "pass"
    print("%s ep %2d: " % (tag, e) + " ".join("x%d %s RAB%+.1f f%.1f" % (xb[i], names[act[i]], q[i, 4] - q[i].max(), Fe[i, 2753]) for i in idx))
