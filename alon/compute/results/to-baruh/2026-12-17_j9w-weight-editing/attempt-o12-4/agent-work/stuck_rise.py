"""Units that differ between 'stuck and standing still' and 'stuck and rising along the pipe' (trial_right1 trace)."""
import numpy as np

w = dict(np.load("work/trial_right1.npz"))
t = np.load("log/calls/002/trace.npz")
a = np.load("work/air_002.npz")
Fe = np.load("work/feats_002.npy")
ep, st, xb, act, rnd = t["episode"], t["step"], t["x_before"], t["action"], t["random"]
H = np.maximum(Fe @ w["7.weight"].T + w["7.bias"], 0)
row, sad, dy = a["row"], a["sad"], a["dy"]
stuck = H[:, 177] > 0
same = np.r_[False, ep[1:] == ep[:-1]]
xprev = np.r_[0, xb[:-1]]
static = stuck & same & (xb == xprev) & (dy == 0)
rising = stuck & same & (sad < 9) & (dy <= -2)
print("stuck-static n=%d, stuck-rising n=%d" % (static.sum(), rising.sum()))
live = list(np.load("work/live_units.npy")) + [177]
res = []
for k in live:
    s, r = H[static, k], H[rising, k]
    d = (r.mean() - s.mean()) / (np.sqrt(0.5 * (r.var() + s.var())) + 1e-6)
    res.append((d, k, s.mean(), np.percentile(s, 5), np.percentile(s, 95), r.mean(), np.percentile(r, 5), np.percentile(r, 95)))
res.sort()
for r_ in res[:6] + res[-6:]:
    print("unit %3d d'=%6.2f static mean %6.2f [p5 %6.2f p95 %6.2f] rising mean %6.2f [p5 %6.2f p95 %6.2f]" % ((r_[1], r_[0]) + tuple(r_[2:])))
