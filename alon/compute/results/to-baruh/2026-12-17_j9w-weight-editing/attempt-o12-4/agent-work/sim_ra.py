"""Offline on step-3 net: R+A -d. Fresh presses suppressed by x region; rising holds cut; goomba-jump presses kept."""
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
    prevA = np.r_[False, np.isin(act[:-1], A)] & same
    sadp = np.r_[99, a["sad"][:-1]]
    air = (a["sad"] < 8.5) & (sadp < 8.5) & same
    rising = air & (a["dy"] <= -1)
    for d in [0.5, 1.0]:
        q1 = q.copy(); q1[:, 2] -= d
        g1 = q1.argmax(1)
        ch = (g0 != g1) & (maxq >= 20)
        fresh = ch & ~prevA & (g0 == 2)
        cut = ch & prevA & rising & np.isin(g0, A) & ~np.isin(g1, A)
        hold_to_hold = ch & np.isin(g0, A) & np.isin(g1, A)
        fx = np.histogram(xb[fresh], bins=[0, 150, 240, 260, 600, 900, 1300, 1700])
        print("call %s R+A -%.1f: changed %d | fresh R+A presses removed %d by x %s | rising holds cut %d | A-hold kept via other A-action %d" % (
            c, d, ch.sum(), fresh.sum(), dict(zip(fx[1][:-1].astype(int).tolist(), fx[0].tolist())), cut.sum(), hold_to_hold.sum()))
