"""Offline: penalize NOOP / left / up / down by delta. What replaces them, and how often (decisions only)."""
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
hes = [0, 6, 7, 8, 9, 10, 11]
for c in ["000", "001"]:
    t = np.load("log/calls/" + c + "/trace.npz")
    q = t["q"].astype(np.float64)
    if c == "001":
        pass
    maxq = q.max(1)
    g0 = q.argmax(1)
    print("=== call", c)
    for d in [1.0, 2.0, 4.0]:
        q1 = q.copy()
        q1[:, hes] -= d
        g1 = q1.argmax(1)
        for name, m in [("normal maxQ>=50", maxq >= 50), ("mid 5..50", (maxq >= 5) & (maxq < 50))]:
            ch = m & (g0 != g1)
            pairs = {}
            for a in g1[ch]:
                pairs[names[a]] = pairs.get(names[a], 0) + 1
            print("  delta %.0f %-16s changed %5.1f%%  replacements: %s" % (d, name, ch.sum() / m.sum() * 100, pairs))
