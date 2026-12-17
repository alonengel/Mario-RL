"""Time series of chosen units for one episode/x-range with a given network: unit_ts2.py CALL NET units ep:x0:x1"""
import sys
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
call, net, units = sys.argv[1], sys.argv[2], [int(u) for u in sys.argv[3].split(",")]
w = dict(np.load(net))
t = np.load("log/calls/" + call + "/trace.npz")
Fe = np.load("work/feats_" + call + ".npy")
ep, xb, act, rnd = t["episode"], t["x_before"], t["action"], t["random"]
H = np.maximum(Fe @ w["7.weight"].T + w["7.bias"], 0)
q = H @ w["9.weight"].T + w["9.bias"]
for spec in sys.argv[4:]:
    e, x0, x1 = map(int, spec.split(":"))
    print("--- ep %d   units: %s" % (e, " ".join("%6d" % u for u in units)))
    for i in np.flatnonzero((ep == e) & (xb >= x0) & (xb <= x1)):
        print("x%5d %-5s%s RAB-RB %6.2f maxQ %5.1f | %s" % (xb[i], names[act[i]], "*" if rnd[i] else " ", q[i, 4] - q[i, 3], q[i].max(),
                                                         " ".join("%6.1f" % H[i, u] for u in units)))
