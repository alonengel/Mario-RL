"""Offline: penalize R+A+B by d on top of trial_right1. Where do decisions change, and do held-A runs get cut?"""
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
A = np.array([2, 4, 5, 7, 9])
w = dict(np.load("work/trial_right1.npz"))
for c in ["000", "001", "002"]:
    t = np.load("log/calls/" + c + "/trace.npz")
    Fe = np.load("work/feats_" + c + ".npy")
    ep, xb, act = t["episode"], t["x_before"], t["action"]
    H = np.maximum(Fe @ w["7.weight"].T + w["7.bias"], 0)
    q = H @ w["9.weight"].T + w["9.bias"]
    g0 = q.argmax(1)
    maxq = q.max(1)
    prevA = np.r_[False, np.isin(g0[:-1], A)] & np.r_[False, ep[1:] == ep[:-1]]
    for d in [0.7, 1.0, 1.5]:
        q1 = q.copy()
        q1[:, 4] -= d
        g1 = q1.argmax(1)
        ch = (g0 != g1) & (maxq >= 20)
        fresh = ch & ~prevA          # was a fresh press of R+A+B (previous greedy had no A)
        held = ch & prevA            # was holding A
        rep_f, rep_h = {}, {}
        for i in np.flatnonzero(fresh):
            rep_f[names[g1[i]]] = rep_f.get(names[g1[i]], 0) + 1
        for i in np.flatnonzero(held):
            rep_h[names[g1[i]]] = rep_h.get(names[g1[i]], 0) + 1
        hx = np.unique(xb[fresh] // 100 * 100, return_counts=True)
        print("call %s d=%.1f: RAB decisions %d, changed %d | fresh presses changed %d -> %s | held changed %d -> %s" % (
            c, d, ((g0 == 4) & (maxq >= 20)).sum(), ch.sum(), fresh.sum(), rep_f, held.sum(), rep_h))
        print("      fresh-press changes by x:", dict(zip(hx[0].tolist(), hx[1].tolist())))
