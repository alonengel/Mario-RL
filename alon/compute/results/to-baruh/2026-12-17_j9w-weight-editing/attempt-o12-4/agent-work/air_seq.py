"""Actions with Mario's template row (0 = not matched / on ground-ish) for an x range: air_seq.py CALL ep:x0:x1 ..."""
import sys
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
call = sys.argv[1]
t = np.load("log/calls/" + call + "/trace.npz")
a = np.load("work/air_" + call + ".npz")
ep, xb, act, rnd = t["episode"], t["x_before"], t["action"], t["random"]
for spec in sys.argv[2:]:
    e, x0, x1 = map(int, spec.split(":"))
    idx = np.flatnonzero((ep == e) & (xb >= x0) & (xb <= x1))
    print("ep %d: " % e + " ".join("%d:%s%s/r%s" % (xb[i], names[act[i]], "*" if rnd[i] else "", a["row"][i] if a["sad"][i] < 8.5 else "-") for i in idx))
