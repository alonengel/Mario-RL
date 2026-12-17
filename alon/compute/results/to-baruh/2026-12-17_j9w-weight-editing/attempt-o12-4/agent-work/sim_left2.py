"""Offline: penalize the 4 left actions by d on top of step 2; replacements overall and at x 600..700."""
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
LEFT = [6, 7, 8, 9]
A = np.array([2, 4, 5, 7, 9])
w = dict(np.load("work/step2.npz"))
for c in ["002", "003"]:
    t = np.load("log/calls/" + c + "/trace.npz")
    Fe = np.load("work/feats_" + c + ".npy")
    xb = t["x_before"]
    H = np.maximum(Fe @ w["7.weight"].T + w["7.bias"], 0)
    q = H @ w["9.weight"].T + w["9.bias"]
    maxq = q.max(1)
    g0 = q.argmax(1)
    print("=== states of call %s, step-2 net: left greedy share (maxQ>=20) %.1f%%" % (c, np.isin(g0[maxq >= 20], LEFT).mean() * 100))
    for d in [1.0, 2.0, 3.0]:
        q1 = q.copy()
        q1[:, LEFT] -= d
        g1 = q1.argmax(1)
        for name, m in [("all maxQ>=20", maxq >= 20), ("x 600-700", (maxq >= 20) & (xb >= 600) & (xb <= 700))]:
            ch = m & (g0 != g1)
            rep = {}
            for a, b in zip(g0[ch], g1[ch]):
                k = names[a] + ">" + names[b]
                rep[k] = rep.get(k, 0) + 1
            print("  d=%.0f %-13s n=%5d changed %5.1f%%  %s" % (d, name, m.sum(), ch.sum() / m.sum() * 100, sorted(rep.items(), key=lambda kv: -kv[1])[:8]))
