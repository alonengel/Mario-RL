"""Units (pre-activations) distinctive for the approach to the goomba pair after pit 2 (x 1470..1515)."""
import numpy as np

w = dict(np.load("work/step3.npz"))
W7, b7 = w["7.weight"], w["7.bias"]
pres, xs, qs = [], [], []
for c in ["000", "001", "002", "003", "004"]:
    Fe = np.load("work/feats_" + c + ".npy")
    t = np.load("log/calls/" + c + "/trace.npz")
    pres.append(Fe @ W7.T + b7); xs.append(t["x_before"]); qs.append(t["q"].max(1))
P, xb, mq = np.concatenate(pres), np.concatenate(xs), np.concatenate(qs)
late = (xb >= 1470) & (xb <= 1515)
other = ~((xb >= 1440) & (xb <= 1560)) & (mq > 20)
print("late n=%d other n=%d" % (late.sum(), other.sum()))
live = list(np.load("work/live_units.npy"))
res = []
for k in live:
    a, b = P[late, k], P[other, k]
    res.append((np.percentile(a, 20) - np.percentile(b, 99), k, np.percentile(a, 20), np.median(a), np.percentile(b, 99), np.percentile(b, 99.9)))
res.sort(reverse=True)
for r in res[:10]:
    print("unit %3d: late p20 %7.2f median %7.2f | other p99 %7.2f p99.9 %7.2f | margin %.2f" % (r[1], r[2], r[3], r[4], r[5], r[0]))
