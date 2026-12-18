import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
t = np.load("log/calls/000/trace.npz")
ep, st, x, q, a, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
h = t["hidden"].astype(np.float32)
N = len(ep)
prev_same = np.r_[False, (ep[1:]==ep[:-1]) & (x[1:]==x[:-1])]
next_same = np.r_[(ep[1:]==ep[:-1]) & (x[1:]==x[:-1]), False]
prev_a = np.r_[-1, a[:-1]]
static = prev_same & next_same
print("static states:", static.sum())
for wall in (434, 594, 722, 898):
    for E in range(30):
        m = static & (ep==E) & (np.abs(x-wall)<=1) & np.isin(prev_a,[1,2,3,4]) & np.isin(a,[1,2,3,4])
        if m.sum() < 4: continue
        best_nonA = np.max(q[m][:, [0,1,3,6,8,10,11]], 1)
        best_A = np.max(q[m][:, [2,4,5,7,9]], 1)
        d31 = np.maximum(q[m,3], q[m,1]) - np.maximum(q[m,2], q[m,4])
        print("wall %d ep %2d n=%3d | bestNonA-bestA: min %.2f med %.2f max %.2f | max(q1,q3)-max(q2,q4): min %.2f med %.2f max %.2f | h349 %.1f-%.1f h463 %.1f-%.1f h137 %.1f-%.1f | acts %s" % (
            wall, E, m.sum(), (best_nonA-best_A).min(), np.median(best_nonA-best_A), (best_nonA-best_A).max(), d31.min(), np.median(d31), d31.max(),
            h[m,349].min(), h[m,349].max(), h[m,463].min(), h[m,463].max(), h[m,137].min(), h[m,137].max(), np.bincount(a[m],minlength=12)))
