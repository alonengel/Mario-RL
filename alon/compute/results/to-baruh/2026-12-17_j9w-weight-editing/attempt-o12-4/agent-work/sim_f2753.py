"""Offline on step-4 net: new unit ReLU(f2753 - T) voting alpha for R+A+B.
Report: per late-approach episode, the first x where R+A+B becomes greedy (x 1460..1520); collateral changes elsewhere."""
import sys
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
w = dict(np.load("work/step4.npz"))
T, al = float(sys.argv[1]), float(sys.argv[2])
for c in ["004", "005"]:
    t = np.load("log/calls/" + c + "/trace.npz")
    Fe = np.load("work/feats_" + c + ".npy")
    ep, xb, act = t["episode"], t["x_before"], t["action"]
    H = np.maximum(Fe @ w["7.weight"].T + w["7.bias"], 0)
    q = H @ w["9.weight"].T + w["9.bias"]
    u = np.maximum(Fe[:, 2753] - T, 0)
    q1 = q.copy(); q1[:, 4] += al * u
    g0, g1 = q.argmax(1), q1.argmax(1)
    late = (xb >= 1460) & (xb <= 1522)
    trig = []
    for e in np.unique(ep[late]):
        idx = np.flatnonzero(late & (ep == e))
        hit = [xb[i] for i in idx if g1[i] == 4 and g0[i] != 4]
        trig.append("ep%d:%s" % (e, hit[0] if hit else "-"))
    ch = (g0 != g1) & ~late
    h = np.histogram(xb[ch], bins=[0, 200, 240, 260, 400, 600, 900, 1200, 1300, 1400, 1460, 2000])
    print("call %s T=%.1f a=%.1f | late triggers: %s" % (c, T, al, " ".join(trig)))
    print("      collateral changes (outside late): %d  x: %s" % (ch.sum(), " ".join("%d-%d:%d" % (h[1][i], h[1][i + 1], h[0][i]) for i in range(len(h[0])) if h[0][i])))
