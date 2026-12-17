"""Where are the rising held-A decisions that a R+A+B penalty of 1.0 would cut? (trial_right1, call 002)"""
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
A = np.array([2, 4, 5, 7, 9])
w = dict(np.load("work/trial_right1.npz"))
c = "002"
t = np.load("log/calls/" + c + "/trace.npz")
a = np.load("work/air_" + c + ".npz")
Fe = np.load("work/feats_" + c + ".npy")
ep, xb, act, st = t["episode"], t["x_before"], t["action"], t["step"]
H = np.maximum(Fe @ w["7.weight"].T + w["7.bias"], 0)
q = H @ w["9.weight"].T + w["9.bias"]
g0 = q.argmax(1)
maxq = q.max(1)
same = np.r_[False, ep[1:] == ep[:-1]]
prevA = np.r_[False, np.isin(act[:-1], A)] & same
sadp = np.r_[99, a["sad"][:-1]]
air = (a["sad"] < 8.5) & (sadp < 8.5) & same
rising = air & (a["dy"] <= -1)
q1 = q.copy()
q1[:, 4] -= 1.0
g1 = q1.argmax(1)
rel = (g0 == 4) & ~np.isin(g1, A) & prevA & (maxq >= 20) & rising
for i in np.flatnonzero(rel):
    j = np.flatnonzero((ep == ep[i]) & (st >= st[i] - 4) & (st <= st[i] + 2))
    print("ep %2d x %4d row %2d dy %+d margin RAB-%s %.2f | context: %s" % (
        ep[i], xb[i], a["row"][i], a["dy"][i], names[g1[i]], q[i, 4] - q[i, g1[i]],
        " ".join("%d:%s" % (xb[k], names[act[k]]) for k in j)))
