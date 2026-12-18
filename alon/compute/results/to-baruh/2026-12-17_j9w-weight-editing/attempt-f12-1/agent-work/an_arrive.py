import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
t = np.load("log/calls/000/trace.npz")
ep, st, x, q, a, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
h = t["hidden"].astype(np.float32)
for wall in (594, 722, 898):
    print("=== wall", wall)
    for E in range(30):
        m = np.flatnonzero(ep==E); xe = x[m]
        j = 1
        while j < len(m):
            if abs(xe[j]-wall)<=1 and xe[j-1] < wall-1 and xe[j-1] > wall-40:
                sl = m[j-2:j+6]
                print("ep%2d s%4d x %s a %s | h349 %s | h463 %s | R %s" % (E, st[m[j]], xe[j-2:j+6], a[sl], h[sl,349], h[sl,463], 0.7*h[sl,349]-h[sl,463]))
                j += 8
            else: j += 1
