"""Offline: add delta to running-right actions R+B and R+A+B (on top of step 1)."""
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
w1 = dict(np.load("work/step1.npz"))
for c in ["000", "001"]:
    t = np.load("log/calls/" + c + "/trace.npz")
    Fe = np.load("work/feats_" + c + ".npy")
    H = np.maximum(Fe @ w1["7.weight"].T + w1["7.bias"], 0)
    q = H @ w1["9.weight"].T + w1["9.bias"]
    xb = t["x_before"]
    maxq = q.max(1)
    g0 = q.argmax(1)
    print("=== call", c)
    for d in [1.0, 2.0, 3.0]:
        q1 = q.copy()
        q1[:, [3, 4]] += d
        g1 = q1.argmax(1)
        for name, m in [("maxQ>=50", maxq >= 50), ("5..50", (maxq >= 5) & (maxq < 50))]:
            ch = m & (g0 != g1)
            frm = {}
            for a in g0[ch]:
                frm[names[a]] = frm.get(names[a], 0) + 1
            print("  +%.0f %-9s changed %5.1f%%  from: %s" % (d, name, ch.sum() / m.sum() * 100, frm))
        ch = (maxq >= 20) & (g0 != g1)
        print("        x of changes (maxQ>=20):", dict(zip(*[list(v) for v in np.unique(xb[ch] // 200 * 200, return_counts=True)])))
