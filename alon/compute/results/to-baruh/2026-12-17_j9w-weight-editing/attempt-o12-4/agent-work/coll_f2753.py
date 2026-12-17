"""Collateral decisions changed by the f2753 unit (T, alpha) outside x 1460..1522, with context."""
import sys
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
w = dict(np.load("work/step4.npz"))
T, al = float(sys.argv[1]), float(sys.argv[2])
for c in ["004", "005"]:
    t = np.load("log/calls/" + c + "/trace.npz")
    a = np.load("work/air_" + c + ".npz")
    Fe = np.load("work/feats_" + c + ".npy")
    ep, xb, act, st = t["episode"], t["x_before"], t["action"], t["step"]
    H = np.maximum(Fe @ w["7.weight"].T + w["7.bias"], 0)
    q = H @ w["9.weight"].T + w["9.bias"]
    u = np.maximum(Fe[:, 2753] - T, 0)
    q1 = q.copy(); q1[:, 4] += al * u
    g0, g1 = q.argmax(1), q1.argmax(1)
    late = (xb >= 1460) & (xb <= 1522)
    for i in np.flatnonzero((g0 != g1) & ~late):
        j = np.flatnonzero((ep == ep[i]) & (st >= st[i] - 3) & (st <= st[i] + 3))
        print("call %s ep %2d x %4d: %s -> %s (u=%.2f, row %s) | context %s" % (
            c, ep[i], xb[i], names[g0[i]], names[g1[i]], u[i], a["row"][i] if a["sad"][i] < 8.5 else "-",
            " ".join("%d:%s" % (xb[k], names[act[k]]) for k in j)))
