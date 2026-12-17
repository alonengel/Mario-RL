"""What would a network choose at given recorded decisions? what_now.py CALL NET ep:x0:x1 ..."""
import sys
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
call, net = sys.argv[1], sys.argv[2]
w = dict(np.load(net))
t = np.load("log/calls/" + call + "/trace.npz")
Fe = np.load("work/feats_" + call + ".npy")
ep, st, xb, act, rnd = t["episode"], t["step"], t["x_before"], t["action"], t["random"]
H = np.maximum(Fe @ w["7.weight"].T + w["7.bias"], 0)
q = H @ w["9.weight"].T + w["9.bias"]
for spec in sys.argv[3:]:
    e, x0, x1 = map(int, spec.split(":"))
    idx = np.flatnonzero((ep == e) & (xb >= x0) & (xb <= x1))
    print("ep %d: " % e + "  ".join("x%d was %s%s -> %s (2nd %s, gap %.2f)" % (
        xb[i], names[act[i]], "*" if rnd[i] else "", names[q[i].argmax()], names[np.argsort(-q[i])[1]],
        np.sort(q[i])[-1] - np.sort(q[i])[-2]) for i in idx))
