import numpy as np

w = dict(np.load("work/step3.npz"))
pres, xs, qs = [], [], []
for c in ["002", "003", "004"]:
    Fe = np.load("work/feats_" + c + ".npy")
    t = np.load("log/calls/" + c + "/trace.npz")
    pres.append(np.maximum(Fe @ w["7.weight"][447] + w["7.bias"][447], 0)); xs.append(t["x_before"]); qs.append(t["q"].max(1))
h, xb, mq = map(np.concatenate, (pres, xs, qs))
bins = list(range(0, 1700, 40))
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (xb >= lo) & (xb < hi) & (mq > 20)
    if m.sum() < 3:
        continue
    print("x %4d-%4d n=%4d  unit447 mean %6.2f  p10 %6.2f  p90 %6.2f" % (lo, hi, m.sum(), h[m].mean(), np.percentile(h[m], 10), np.percentile(h[m], 90)))
