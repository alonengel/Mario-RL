import sys, json
import numpy as np
names = ["NOOP","R","R+A","R+B","RAB","A","L","L+A","L+B","LAB","D","U"]
call = sys.argv[1]; x0, x1 = int(sys.argv[2]), int(sys.argv[3])
t = np.load("log/calls/%s/trace.npz" % call); res = json.load(open("log/calls/%s/result.json" % call))
ep, xb, act, rnd, q = t["episode"], t["x_before"], t["action"], t["random"], t["q"]
for e in range(30):
    r = res["episodes"][e]
    if r["max_x"] < x1: continue
    idx = np.flatnonzero((ep == e) & (xb >= x0) & (xb <= x1))
    if len(idx) == 0: continue
    seq = " ".join("%d:%s%s" % (xb[i], names[act[i]], "*" if rnd[i] else "") for i in range(idx[0], idx[-1] + 1))
    print("ep %2d (max %4d): %s" % (e, r["max_x"], seq))
