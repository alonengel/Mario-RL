"""Offline on step-2 net: left actions -dl, A (5) -da. Replacements overall and at x 600..700."""
import sys
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
LEFT = [6, 7, 8, 9]
A = np.array([2, 4, 5, 7, 9])
w = dict(np.load("work/step2.npz"))
dl, da = float(sys.argv[1]), float(sys.argv[2])
for c in ["002", "003"]:
    t = np.load("log/calls/" + c + "/trace.npz")
    Fe = np.load("work/feats_" + c + ".npy")
    xb, ep = t["x_before"], t["episode"]
    H = np.maximum(Fe @ w["7.weight"].T + w["7.bias"], 0)
    q = H @ w["9.weight"].T + w["9.bias"]
    maxq = q.max(1)
    g0 = q.argmax(1)
    q1 = q.copy()
    q1[:, LEFT] -= dl
    q1[:, 5] -= da
    g1 = q1.argmax(1)
    for name, m in [("all maxQ>=20", maxq >= 20), ("x 600-700", (maxq >= 20) & (xb >= 600) & (xb <= 700)), ("stuck(177>2)", H[:, 177] > 2)]:
        ch = m & (g0 != g1)
        rep = {}
        for a, b in zip(g0[ch], g1[ch]):
            k = names[a] + ">" + names[b]
            rep[k] = rep.get(k, 0) + 1
        a0, a1 = np.isin(g0, A), np.isin(g1, A)
        print("call %s %-13s n=%5d changed %5.1f%% (A-hold lost %d, A gained %d) %s" % (
            c, name, m.sum(), ch.sum() / m.sum() * 100, (ch & a0 & ~a1).sum(), (ch & ~a0 & a1).sum(),
            sorted(rep.items(), key=lambda kv: -kv[1])[:7]))
