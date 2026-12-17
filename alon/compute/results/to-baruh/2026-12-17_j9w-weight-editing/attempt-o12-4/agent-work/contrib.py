"""Per-unit contribution to (best non-right action - best right action) at chosen decisions (step-1 net)."""
import sys
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
RIGHT = [1, 2, 3, 4]
NONR = [0, 5, 6, 7, 8, 9, 10, 11]
call = sys.argv[1]
w = dict(np.load(sys.argv[2]))
t = np.load("log/calls/" + call + "/trace.npz")
Fe = np.load("work/feats_" + call + ".npy")
ep, st, xb = t["episode"], t["step"], t["x_before"]
H = np.maximum(Fe @ w["7.weight"].T + w["7.bias"], 0)
q = H @ w["9.weight"].T + w["9.bias"]
tot = np.zeros(512)
n = 0
for spec in sys.argv[3:]:
    e, s0, s1 = map(int, spec.split(":"))
    for i in np.flatnonzero((ep == e) & (st >= s0) & (st <= s1)):
        a = NONR[np.argmax(q[i, NONR])]
        b = RIGHT[np.argmax(q[i, RIGHT])]
        c = H[i] * (w["9.weight"][a] - w["9.weight"][b])
        tot += c
        n += 1
        top = np.argsort(-c)[:5]
        print("ep %d s%d x%d: %s - %s = %.2f (bias part %.2f) | top units: %s" % (
            e, st[i], xb[i], names[a], names[b], q[i, a] - q[i, b], w["9.bias"][a] - w["9.bias"][b],
            ", ".join("%d:%.2f" % (k, c[k]) for k in top)))
top = np.argsort(-tot)[:10]
print("summed over %d decisions, top units:" % n, ", ".join("%d:%.1f" % (k, tot[k]) for k in top))
