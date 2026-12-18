import numpy as np, sys
np.set_printoptions(precision=1, suppress=True, linewidth=250)
t = np.load("log/calls/000/trace.npz")
ep, st, x, q, a, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
h = t["hidden"].astype(np.float32)
E, lo, hi = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
S = [137,463,244,335,129,148,446,322,349,367,379,432,93,486]
M = [79,102,267,313,471,15,20,429,447]
m = np.flatnonzero(ep==E)[lo:hi]
print("S units", S, " M units", M)
for i in m:
    print("s%4d x%5d a%2d%s qmax%6.1f q4-qmax%6.1f | S %s | M %s" % (st[i], x[i], a[i], "*" if rnd[i] else " ", q[i].max(), q[i,4]-q[i].max(), h[i,S], h[i,M]))
