"""For episodes with cue-collateral at x 1280..1370 (step-5 net, T=4, a=12): show actions, cue value, and greedy with cue."""
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
w = dict(np.load("work/step5.npz"))
T, al = 4.0, 12.0
c = "006"
t = np.load("log/calls/" + c + "/trace.npz")
a = np.load("work/air_" + c + ".npz")
Fe = np.load("work/feats_" + c + ".npy")
ep, xb, act = t["episode"], t["x_before"], t["action"]
H = np.maximum(Fe @ w["7.weight"].T + w["7.bias"], 0)
q = H @ w["9.weight"].T + w["9.bias"]
u = np.maximum(Fe[:, 2753] - T, 0)
q1 = q.copy(); q1[:, 4] += al * u
g0, g1 = q.argmax(1), q1.argmax(1)
coll = (g0 != g1) & (xb >= 1280) & (xb <= 1370)
for e in np.unique(ep[coll]):
    idx = np.flatnonzero((ep == e) & (xb >= 1270) & (xb <= 1480))
    print("ep %d: " % e + " ".join("%d:%s%s/f%.1f/r%s" % (xb[i], names[act[i]], "->RAB" if g1[i] != g0[i] else "", Fe[i, 2753],
                                                         a["row"][i] if a["sad"][i] < 8.5 else "-") for i in idx))
