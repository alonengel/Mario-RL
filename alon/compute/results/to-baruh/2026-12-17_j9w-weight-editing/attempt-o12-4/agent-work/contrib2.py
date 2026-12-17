"""Per-unit contributions to Q[a]-Q[b] at chosen decisions: contrib2.py CALL NET a b ep:s0:s1 ..."""
import sys
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
call, net, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
w = dict(np.load(net))
t = np.load("log/calls/" + call + "/trace.npz")
Fe = np.load("work/feats_" + call + ".npy")
ep, st, xb = t["episode"], t["step"], t["x_before"]
H = np.maximum(Fe @ w["7.weight"].T + w["7.bias"], 0)
q = H @ w["9.weight"].T + w["9.bias"]
d = w["9.weight"][a] - w["9.weight"][b]
tot, n = np.zeros(512), 0
for spec in sys.argv[5:]:
    e, s0, s1 = map(int, spec.split(":"))
    for i in np.flatnonzero((ep == e) & (st >= s0) & (st <= s1)):
        c = H[i] * d
        tot += c
        n += 1
        top = np.argsort(-c)[:6]
        print("ep %d s%d x%d: %s-%s = %.2f | %s" % (e, st[i], xb[i], names[a], names[b], q[i, a] - q[i, b],
                                                 ", ".join("%d:%.2f(h=%.1f)" % (k, c[k], H[i, k]) for k in top)))
top = np.argsort(-tot)[:8]
print("sum over %d decisions:" % n, ", ".join("%d:%.1f" % (k, tot[k]) for k in top))
