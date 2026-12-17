"""Offline: subtract delta from the 4 left actions (on top of step 1). Replacement actions and where."""
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
LEFT = [6, 7, 8, 9]
w1 = dict(np.load("work/step1.npz"))
for c in ["000", "001"]:
    t = np.load("log/calls/" + c + "/trace.npz")
    Fe = np.load("work/feats_" + c + ".npy")
    H = np.maximum(Fe @ w1["7.weight"].T + w1["7.bias"], 0)
    q = H @ w1["9.weight"].T + w1["9.bias"]
    xb = t["x_before"]
    maxq = q.max(1)
    g0 = q.argmax(1)
    print("=== call", c, " left greedy share (maxQ>=20): %.1f%%" % (np.isin(g0[maxq >= 20], LEFT).mean() * 100))
    for d in [1.0, 2.0, 3.0, 5.0]:
        q1 = q.copy()
        q1[:, LEFT] -= d
        g1 = q1.argmax(1)
        for name, m in [("maxQ>=50", maxq >= 50), ("5..50", (maxq >= 5) & (maxq < 50)), ("pit 1070-1120", (xb >= 1070) & (xb <= 1120) & (maxq > 20))]:
            ch = m & (g0 != g1)
            rep = {}
            for a in g1[ch]:
                rep[names[a]] = rep.get(names[a], 0) + 1
            print("  delta %.0f %-14s n=%5d changed %5.1f%% -> %s" % (d, name, m.sum(), ch.sum() / max(m.sum(), 1) * 100, rep))
