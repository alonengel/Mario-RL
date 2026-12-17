"""Mean activation of chosen units by x bin (normal + mid play, both traces)."""
import sys
import numpy as np

units = [int(u) for u in sys.argv[1].split(",")]
Hs, xs, qs = [], [], []
for c in ["000", "001"]:
    t = np.load("log/calls/" + c + "/trace.npz")
    Hs.append(t["hidden"].astype(np.float32)); xs.append(t["x_before"]); qs.append(t["q"].max(1))
H, xb, mq = np.concatenate(Hs), np.concatenate(xs), np.concatenate(qs)
m = mq > 20
bins = list(range(0, 1300, 50)) + [1400, 1600, 1800]
print("x bin      n  " + " ".join("%7d" % u for u in units))
for lo, hi in zip(bins[:-1], bins[1:]):
    s = m & (xb >= lo) & (xb < hi)
    if s.sum() == 0:
        continue
    print("%4d-%4d %4d  " % (lo, hi, s.sum()) + " ".join("%7.2f" % H[s, u].mean() for u in units))
