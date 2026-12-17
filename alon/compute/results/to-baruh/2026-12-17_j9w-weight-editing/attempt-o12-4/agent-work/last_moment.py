"""For deaths at x 1515..1530 (step 3), margins of jump actions vs the greedy action in the last decisions."""
import json
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
t = np.load("log/calls/004/trace.npz")
res = json.load(open("log/calls/004/result.json"))
ep, xb, q, act = t["episode"], t["x_before"], t["q"], t["action"]
for e in range(30):
    r = res["episodes"][e]
    if not (1515 <= r["max_x"] <= 1530):
        continue
    idx = np.flatnonzero(ep == e)[-4:]
    print("ep %2d: " % e + " | ".join("x%d %s: A%+.1f R+A%+.1f RAB%+.1f" % (
        xb[i], names[act[i]], q[i, 5] - q[i].max(), q[i, 2] - q[i].max(), q[i, 4] - q[i].max()) for i in idx))
