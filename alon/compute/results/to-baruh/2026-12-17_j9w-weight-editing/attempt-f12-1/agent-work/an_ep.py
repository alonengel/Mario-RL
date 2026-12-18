import numpy as np, json, sys
np.set_printoptions(precision=2, suppress=True, linewidth=250)
call, E, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
t = np.load("log/calls/%s/trace.npz"%call)
ep, st, x, q, a, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
m = np.flatnonzero(ep==E)
for i in m[lo:hi]:
    print("s%4d x%5d a%2d%s  q %s" % (st[i], x[i], a[i], "*" if rnd[i] else " ", q[i]))
