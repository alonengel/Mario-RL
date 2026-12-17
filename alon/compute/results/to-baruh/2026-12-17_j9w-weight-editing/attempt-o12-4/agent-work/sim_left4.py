"""Offline on step-2 net: bias variants. Report what L+A turns into, A-holds lost, total changes."""
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
A = np.array([2, 4, 5, 7, 9])
w = dict(np.load("work/step2.npz"))
variants = {
    "left-2": {6: -2, 7: -2, 8: -2, 9: -2},
    "left-2 UD-2": {6: -2, 7: -2, 8: -2, 9: -2, 10: -2, 11: -2},
    "left-2 UD-2 RA+0.5": {6: -2, 7: -2, 8: -2, 9: -2, 10: -2, 11: -2, 2: 0.5},
    "left-3 UD-3 RA+1": {6: -3, 7: -3, 8: -3, 9: -3, 10: -3, 11: -3, 2: 1.0},
}
for c in ["002", "003"]:
    t = np.load("log/calls/" + c + "/trace.npz")
    Fe = np.load("work/feats_" + c + ".npy")
    xb = t["x_before"]
    H = np.maximum(Fe @ w["7.weight"].T + w["7.bias"], 0)
    q = H @ w["9.weight"].T + w["9.bias"]
    maxq = q.max(1)
    g0 = q.argmax(1)
    for vn, v in variants.items():
        q1 = q.copy()
        for k, dv in v.items():
            q1[:, k] += dv
        g1 = q1.argmax(1)
        m = maxq >= 20
        ch = m & (g0 != g1)
        a0, a1 = np.isin(g0, A), np.isin(g1, A)
        la = m & (g0 == 7) & (g1 != 7)
        rep = {}
        for b in g1[la]:
            rep[names[b]] = rep.get(names[b], 0) + 1
        reg = (xb >= 600) & (xb <= 700) & m
        print("call %s %-20s changed %4.1f%% | A-hold lost %3d gained %3d | L+A -> %s | x600-700 changed %d" % (
            c, vn, ch.sum() / m.sum() * 100, (ch & a0 & ~a1).sum(), (ch & ~a0 & a1).sum(), rep, (ch & reg).sum()))
