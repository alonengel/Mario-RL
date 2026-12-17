import sys
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
w = dict(np.load("base.npz"))
t = np.load("log/calls/000/trace.npz")
Fe = np.load("work/feats_000.npy")
ep, st, xb, act, rnd = t["episode"], t["step"], t["x_before"], t["action"], t["random"]
pre = Fe @ (w["7.weight"][349] + w["7.weight"][367]) + w["7.bias"][349] + w["7.bias"][367]
for spec in sys.argv[1:]:
    e, s0, s1 = map(int, spec.split(":"))
    idx = np.flatnonzero((ep == e) & (st >= s0) & (st <= s1))
    print("ep %d: " % e + "  ".join("%d:%s%s x%d sum%.0f" % (st[i], names[act[i]], "*" if rnd[i] else "", xb[i], pre[i]) for i in idx))
