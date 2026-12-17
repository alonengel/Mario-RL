"""Last decisions of games that died beyond x0."""
import sys
import json
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
call, x0, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
t = np.load("log/calls/" + call + "/trace.npz")
res = json.load(open("log/calls/" + call + "/result.json"))
ep, xb, act, rnd, q = t["episode"], t["x_before"], t["action"], t["random"], t["q"]
for e in range(30):
    r = res["episodes"][e]
    if r["max_x"] < x0:
        continue
    idx = np.flatnonzero(ep == e)[-n:]
    print("ep %2d max %4d %s: %s" % (e, r["max_x"], r["end"], " ".join("%d:%s%s(%.0f)" % (xb[i], names[act[i]], "*" if rnd[i] else "", q[i].max()) for i in idx)))
