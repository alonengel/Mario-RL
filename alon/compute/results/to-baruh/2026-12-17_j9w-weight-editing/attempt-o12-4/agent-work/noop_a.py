"""Where does the step-3 net choose NOOP / A, airborne or not, and what replaces them under a penalty."""
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
A = np.array([2, 4, 5, 7, 9])
w = dict(np.load("work/step3.npz"))
for c in ["004"]:
    t = np.load("log/calls/" + c + "/trace.npz")
    a = np.load("work/air_" + c + ".npz")
    Fe = np.load("work/feats_" + c + ".npy")
    ep, xb = t["episode"], t["x_before"]
    H = np.maximum(Fe @ w["7.weight"].T + w["7.bias"], 0)
    q = H @ w["9.weight"].T + w["9.bias"]
    g = q.argmax(1)
    maxq = q.max(1)
    same = np.r_[False, ep[1:] == ep[:-1]]
    sadp = np.r_[99, a["sad"][:-1]]
    air = (a["sad"] < 8.5) & (sadp < 8.5) & same
    for act_id in [0, 5]:
        m = (g == act_id) & (maxq >= 20)
        print("%s chosen %d times (maxQ>=20): airborne %d (rising %d, falling %d), not airborne %d" % (
            names[act_id], m.sum(), (m & air).sum(), (m & air & (a["dy"] <= -1)).sum(), (m & air & (a["dy"] >= 1)).sum(), (m & ~air).sum()))
        h = np.histogram(xb[m], bins=[0, 300, 600, 700, 900, 1100, 1300, 1500, 1700])
        print("     x-hist:", dict(zip([int(v) for v in h[1][:-1]], h[0].tolist())))
        for d in [1.0, 2.0]:
            q1 = q.copy(); q1[:, act_id] -= d
            g1 = q1.argmax(1)
            ch = m & (g1 != act_id)
            rep = {}
            for b in g1[ch]:
                rep[names[b]] = rep.get(names[b], 0) + 1
            print("     penalty %.0f: %d change -> %s" % (d, ch.sum(), rep))
