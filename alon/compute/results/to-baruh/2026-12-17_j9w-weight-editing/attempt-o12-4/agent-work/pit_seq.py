"""Print every approach to the first pit (x 1020..1140) with actions and a few unit activations."""
import json
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
A = [2, 4, 5, 7, 9]
N = [0, 1, 3, 6, 8, 10, 11]
units = [370, 432, 37, 181, 213]
for c in ["000", "001"]:
    t = np.load("log/calls/" + c + "/trace.npz")
    res = json.load(open("log/calls/" + c + "/result.json"))
    ep, st, xb, q, act, rnd, H = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"], t["hidden"].astype(np.float32)
    for e in range(30):
        idx = np.flatnonzero((ep == e) & (xb >= 1020) & (xb <= 1140))
        if len(idx) == 0:
            continue
        r = res["episodes"][e]
        print("--- call %s ep %d  max_x %d  %s" % (c, e, r["max_x"], r["end"]))
        line = []
        for i in range(idx[0], idx[-1] + 1):
            pa = q[i, A].max() - q[i, N].max()
            line.append("%d:%s%s(%.0f|%.1f)" % (xb[i], names[act[i]], "*" if rnd[i] else "", q[i].max(), pa))
        print("   " + "  ".join(line))
