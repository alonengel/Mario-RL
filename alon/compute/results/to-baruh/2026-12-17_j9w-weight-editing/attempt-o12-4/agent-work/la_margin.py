"""Margin of L+A over the best other action (step-2 net) at chosen decisions of call 003."""
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
w = dict(np.load("work/step2.npz"))
t = np.load("log/calls/003/trace.npz")
Fe = np.load("work/feats_003.npy")
ep, xb, act = t["episode"], t["x_before"], t["action"]
H = np.maximum(Fe @ w["7.weight"].T + w["7.bias"], 0)
q = H @ w["9.weight"].T + w["9.bias"]
def show(label, e, xs):
    out = []
    for x in xs:
        i = np.flatnonzero((ep == e) & (xb == x))[0]
        o = q[i].copy(); o[7] = -1e9
        out.append("x%d %s: L+A-best(%s)=%+.2f" % (x, names[act[i]], names[o.argmax()], q[i, 7] - o.max()))
    print(label, "ep", e, " | ".join(out))
show("SAVING ", 7, [1510, 1521])
show("SAVING ", 18, [1479, 1512])
show("HARMFUL", 22, [611, 622])
show("HARMFUL", 3, [607, 618])
show("HARMFUL", 16, [618, 640])
show("HARMFUL", 8, [747, 764, 773, 780])
show("HARMFUL", 9, [747, 774, 785, 793])
show("HARMFUL", 23, [744, 766, 777, 787])
# all greedy L+A decisions in normal play: margin distribution
m = (q.argmax(1) == 7) & (q.max(1) > 20)
o = q.copy(); o[:, 7] = -1e9
marg = q[m, 7] - o[m].max(1)
print("all greedy L+A (maxQ>20): n=%d margin pct 25/50/75/90: %s" % (m.sum(), np.round(np.percentile(marg, [25, 50, 75, 90]), 2)))
