"""R+A+B minus R+B at x 150..240 for every episode in a call (with greedy action)."""
import sys
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
call = sys.argv[1]
t = np.load("log/calls/" + call + "/trace.npz")
ep, xb, q, act, rnd = t["episode"], t["x_before"], t["q"], t["action"], t["random"]
for e in range(30):
    idx = np.flatnonzero((ep == e) & (xb >= 150) & (xb <= 240))
    print("ep %2d " % e + " ".join("%d:%s%s(%+.1f)" % (xb[i], names[act[i]], "*" if rnd[i] else "", q[i, 4] - q[i, 3]) for i in idx))
