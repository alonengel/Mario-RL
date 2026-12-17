"""Offline: +delta to all 4 right actions (on top of step 1). How do A-holding / A-releasing decisions change?"""
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
A = np.array([2, 4, 5, 7, 9])
RIGHT = [1, 2, 3, 4]
w1 = dict(np.load("work/step1.npz"))
for c in ["000", "001"]:
    t = np.load("log/calls/" + c + "/trace.npz")
    Fe = np.load("work/feats_" + c + ".npy")
    H = np.maximum(Fe @ w1["7.weight"].T + w1["7.bias"], 0)
    q = H @ w1["9.weight"].T + w1["9.bias"]
    maxq = q.max(1)
    g0 = q.argmax(1)
    print("=== call", c)
    for d in [0.5, 1.0, 2.0]:
        q1 = q.copy()
        q1[:, RIGHT] += d
        g1 = q1.argmax(1)
        m = (maxq >= 20) & (g0 != g1)
        a0, a1 = np.isin(g0, A), np.isin(g1, A)
        print("  +%.1f: changed %.1f%% of maxQ>=20 decisions; of the changes: noA->noA %d, noA->A %d, A->A %d, A->noA %d" % (
            d, m.sum() / (maxq >= 20).sum() * 100, (m & ~a0 & ~a1).sum(), (m & ~a0 & a1).sum(), (m & a0 & a1).sum(), (m & a0 & ~a1).sum()))
        tr = {}
        for x, y in zip(g0[m], g1[m]):
            tr[names[x] + ">" + names[y]] = tr.get(names[x] + ">" + names[y], 0) + 1
        print("        ", sorted(tr.items(), key=lambda kv: -kv[1])[:10])
