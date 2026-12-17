"""Classify held-A decisions that a R+A+B penalty turns into a release: rising / falling / not airborne."""
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
A = np.array([2, 4, 5, 7, 9])
w = dict(np.load("work/trial_right1.npz"))
c = "002"
t = np.load("log/calls/" + c + "/trace.npz")
a = np.load("work/air_" + c + ".npz")
Fe = np.load("work/feats_" + c + ".npy")
ep, xb, act, st = t["episode"], t["x_before"], t["action"], t["step"]
H = np.maximum(Fe @ w["7.weight"].T + w["7.bias"], 0)
q = H @ w["9.weight"].T + w["9.bias"]
g0 = q.argmax(1)
maxq = q.max(1)
same = np.r_[False, ep[1:] == ep[:-1]]
prevA = np.r_[False, np.isin(act[:-1], A)] & same      # actual previous action (incl. random)
sadp = np.r_[99, a["sad"][:-1]]
air = (a["sad"] < 8.5) & (sadp < 8.5) & same
rising, falling = air & (a["dy"] <= -1), air & (a["dy"] >= 1)
for d in [0.7, 1.0, 1.5]:
    q1 = q.copy()
    q1[:, 4] -= d
    g1 = q1.argmax(1)
    rel = (g0 == 4) & ~np.isin(g1, A) & prevA & (maxq >= 20)
    print("d=%.1f held R+A+B -> release: %d  (rising %d, falling %d, other %d)" % (
        d, rel.sum(), (rel & rising).sum(), (rel & falling).sum(), (rel & ~rising & ~falling).sum()))
    keep = (g0 == 4) & prevA & (maxq >= 20)
    print("        all held R+A+B decisions: %d (rising %d, falling %d)" % (keep.sum(), (keep & rising).sum(), (keep & falling).sum()))
# goomba jump presses around x 240..255: do they survive?
for d in [0.7, 1.0, 1.5]:
    q1 = q.copy(); q1[:, 4] -= d; g1 = q1.argmax(1)
    m = (xb >= 238) & (xb <= 256) & (g0 == 4) & ~prevA
    print("d=%.1f fresh R+A+B presses at x 238..256: %d, still pressed after penalty: %d" % (d, m.sum(), (m & np.isin(g1, A)).sum()))
