"""Step-5 net + unit ReLU(f2753 - T) voting alpha for R+A+B. Late triggers (x 1460..1515) and collateral elsewhere."""
import sys
import json
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
w = dict(np.load("work/step5.npz"))
T, al = float(sys.argv[1]), float(sys.argv[2])
for c in ["005", "006"]:
    t = np.load("log/calls/" + c + "/trace.npz")
    res = json.load(open("log/calls/" + c + "/result.json"))
    Fe = np.load("work/feats_" + c + ".npy")
    ep, xb = t["episode"], t["x_before"]
    H = np.maximum(Fe @ w["7.weight"].T + w["7.bias"], 0)
    q = H @ w["9.weight"].T + w["9.bias"]
    u = np.maximum(Fe[:, 2753] - T, 0)
    q1 = q.copy(); q1[:, 4] += al * u
    g0, g1 = q.argmax(1), q1.argmax(1)
    late = (xb >= 1460) & (xb <= 1515)
    dying = [e for e in range(30) if 1515 <= res["episodes"][e]["max_x"] <= 1530]
    trig = sum(any(g1[i] == 4 and g0[i] != 4 for i in np.flatnonzero(late & (ep == e))) for e in dying)
    ch = (g0 != g1) & ~late
    print("call %s T=%.1f a=%.0f: triggers in %d of %d dying games | collateral %d at x %s" % (
        c, T, al, trig, len(dying), ch.sum(), sorted(set((xb[ch] // 10 * 10).tolist()))))
