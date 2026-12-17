"""Print Q - max(Q) for all actions over a range of steps."""
import sys
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
call = sys.argv[1]
t = np.load("log/calls/" + call + "/trace.npz")
ep, st, xb, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
print("               " + " ".join("%6s" % n for n in names))
for spec in sys.argv[2:]:
    e, s0, s1 = map(int, spec.split(":"))
    print("--- ep", e)
    for i in np.flatnonzero((ep == e) & (st >= s0) & (st <= s1)):
        r = q[i] - q[i].max()
        print("s%4d x%5d %-5s%s" % (st[i], xb[i], names[act[i]], "*" if rnd[i] else " ") + " ".join("%6.2f" % v for v in r) + "   max %.1f" % q[i].max())
