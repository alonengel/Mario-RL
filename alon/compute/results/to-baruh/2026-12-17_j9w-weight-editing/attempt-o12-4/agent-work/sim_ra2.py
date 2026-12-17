"""Offline on step-4 net: R+A -d. Fresh presses removed by x, rising holds cut, and the specific decisions of interest."""
import sys
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
A = np.array([2, 4, 5, 7, 9])
d = float(sys.argv[1])
w = dict(np.load("work/step4.npz"))
for c in ["004", "005"]:
    t = np.load("log/calls/" + c + "/trace.npz")
    a = np.load("work/air_" + c + ".npz")
    Fe = np.load("work/feats_" + c + ".npy")
    ep, xb, act = t["episode"], t["x_before"], t["action"]
    H = np.maximum(Fe @ w["7.weight"].T + w["7.bias"], 0)
    q = H @ w["9.weight"].T + w["9.bias"]
    g0 = q.argmax(1)
    q1 = q.copy(); q1[:, 2] -= d
    g1 = q1.argmax(1)
    maxq = q.max(1)
    same = np.r_[False, ep[1:] == ep[:-1]]
    prevA = np.r_[False, np.isin(g0[:-1], A)] & same
    sadp = np.r_[99, a["sad"][:-1]]
    air = (a["sad"] < 8.5) & (sadp < 8.5) & same
    rising = air & (a["dy"] <= -1)
    ch = (g0 != g1) & (maxq >= 20)
    fresh = ch & ~prevA & (g0 == 2) & ~np.isin(g1, A)
    cut = ch & prevA & rising & np.isin(g0, A) & ~np.isin(g1, A)
    kept = ch & np.isin(g0, A) & np.isin(g1, A)
    h = np.histogram(xb[fresh], bins=[0, 150, 230, 260, 440, 600, 760, 1100, 1300, 1400, 1700])
    print("call %s R+A -%.2f: changed %d | fresh R+A presses removed %d: %s | rising holds cut %d | hold kept by another A-action %d" % (
        c, d, ch.sum(), fresh.sum(), " ".join("%d-%d:%d" % (h[1][i], h[1][i + 1], h[0][i]) for i in range(len(h[0])) if h[0][i]), cut.sum(), kept.sum()))
