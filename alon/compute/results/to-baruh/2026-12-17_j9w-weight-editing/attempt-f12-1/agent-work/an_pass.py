import numpy as np
t = np.load("log/calls/000/trace.npz")
ep, st, x, a, rnd = t["episode"], t["step"], t["x_before"], t["action"], t["random"]
for E in range(30):
    m = np.flatnonzero(ep==E); xe = x[m]; ae = a[m]
    for wall in (434, 594, 722, 898):
        at = np.flatnonzero((xe>=wall-1)&(xe<=wall+1))
        if len(at)>=2 and xe.max()>wall+20:
            # last index at wall before passing
            first_pass = np.flatnonzero(xe>wall+3)[0]
            n_at = (at<first_pass).sum()
            if n_at>=2:
                k = at[at<first_pass][-1]
                print("ep",E,"wall",wall,"decisions at wall",n_at,"| actions from 6 before leaving:", ae[max(0,k-6):k+10], "x:", xe[max(0,k-6):k+10])
