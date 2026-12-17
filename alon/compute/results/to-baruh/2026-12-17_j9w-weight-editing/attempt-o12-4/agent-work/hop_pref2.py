"""Fresh R+A / R+A+B presses at x 150..235 vs the goomba-jump presses at x 238..256, step-3 net, call 004.
Margin = Q[pressed action] - Q[R+B]."""
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
A = [2, 4, 5, 7, 9]
for c in ["004"]:
    t = np.load("log/calls/" + c + "/trace.npz")
    ep, xb, q, act, rnd = t["episode"], t["x_before"], t["q"], t["action"], t["random"]
    same = np.r_[False, ep[1:] == ep[:-1]]
    prevA = np.r_[False, np.isin(act[:-1], A)] & same
    fresh = np.isin(act, [2, 4]) & ~prevA & ~rnd
    for lo, hi, lab in [(150, 235, "hops"), (238, 256, "goomba jump")]:
        m = fresh & (xb >= lo) & (xb <= hi)
        mg = q[m, act[m]] - q[m, 3]
        print("%-12s n=%2d  actions %s  margin over R+B: %s" % (lab, m.sum(), [names[a] for a in act[m]], np.round(np.sort(mg), 2)))
