"""Offline on step-3 net: +d on R, R+A, R+B, R+A+B (i.e. vs NOOP and A). Changes, A-holds lost/gained, by x."""
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
A = np.array([2, 4, 5, 7, 9])
w = dict(np.load("work/step3.npz"))
for c in ["003", "004"]:
    t = np.load("log/calls/" + c + "/trace.npz")
    a = np.load("work/air_" + c + ".npz")
    Fe = np.load("work/feats_" + c + ".npy")
    ep, xb, act = t["episode"], t["x_before"], t["action"]
    H = np.maximum(Fe @ w["7.weight"].T + w["7.bias"], 0)
    q = H @ w["9.weight"].T + w["9.bias"]
    g0 = q.argmax(1)
    maxq = q.max(1)
    same = np.r_[False, ep[1:] == ep[:-1]]
    sadp = np.r_[99, a["sad"][:-1]]
    air = (a["sad"] < 8.5) & (sadp < 8.5) & same
    rising = air & (a["dy"] <= -1)
    for d in [1.0]:
        q1 = q.copy(); q1[:, [1, 2, 3, 4]] += d
        g1 = q1.argmax(1)
        ch = (g0 != g1) & (maxq >= 20)
        tr = {}
        for x_, y_ in zip(g0[ch], g1[ch]):
            k = names[x_] + ">" + names[y_]
            tr[k] = tr.get(k, 0) + 1
        a0, a1 = np.isin(g0, A), np.isin(g1, A)
        print("call %s +%.0f: changed %d (%.1f%%) | rising: A-hold lost %d, gained %d | ground/other: release lost %d" % (
            c, d, ch.sum(), ch.sum() / (maxq >= 20).sum() * 100, (ch & rising & a0 & ~a1).sum(), (ch & rising & ~a0 & a1).sum(),
            (ch & ~air & ~a0 & a1).sum()))
        print("     ", sorted(tr.items(), key=lambda kv: -kv[1])[:8])
