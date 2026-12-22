"""conv3 channels: which ones carry 'Mario moved down / up between frames'?  (statistics on the baseline trace)"""
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=2, suppress=True)
t, r = load_trace(0)
w = load_w()
d = describe_all(t)
s, valid = stacks(t)
keep = valid & (d["mr"] >= 0) & (t["step"] < 400)
c3, c1 = feats(w, s[keep])
print("conv3 feats", c3.shape, "mean", c3.mean(), "frac active", (c3 > 0).mean())
dk = {k: v[keep] for k, v in d.items()}
# Mario row in each of the 4 frames
def mrow(p):
    ms = np.argwhere(p == 3)
    return ms[:, 0].max() if len(ms) else -1
sk = s[keep]
rows = np.array([[mrow(sk[i, f]) for f in range(4)] for i in range(len(sk))])
ok = (rows >= 0).all(1)
d32 = rows[:, 3] - rows[:, 2]
d31 = rows[:, 3] - rows[:, 1]
fall = ok & ((d32 > 0) | (d31 > 0))
rise = ok & ((d32 < 0) | (d31 < 0)) & ~fall
still = ok & (d32 == 0) & (d31 == 0)
print("fall", fall.sum(), "rise", rise.sum(), "still", still.sum())
smax = c3.max(axis=(2, 3)); ssum = c3.sum(axis=(2, 3))
def sep(stat, a, b):
    A, B = stat[a], stat[b]
    return (A.mean(0) - B.mean(0)) / (np.sqrt(0.5 * (A.var(0) + B.var(0))) + 1e-6)
for name, stat in [("max", smax), ("sum", ssum)]:
    dp = sep(stat, fall, ~fall & ok)
    o = np.argsort(-np.abs(dp))[:10]
    print(f"\nchannel {name}: fall vs not-fall")
    for k in o:
        print(f"  ch {k:2d} d' {dp[k]:+.2f} mean fall {stat[fall, k].mean():6.2f} rise {stat[rise, k].mean():6.2f} still {stat[still, k].mean():6.2f} | frac>0 fall {(stat[fall, k] > 0).mean():.2f} rise {(stat[rise, k] > 0).mean():.2f} still {(stat[still, k] > 0).mean():.2f}")
    dp = sep(stat, rise, ~rise & ok)
    o = np.argsort(-np.abs(dp))[:10]
    print(f"channel {name}: rise vs not-rise")
    for k in o:
        print(f"  ch {k:2d} d' {dp[k]:+.2f} mean fall {stat[fall, k].mean():6.2f} rise {stat[rise, k].mean():6.2f} still {stat[still, k].mean():6.2f} | frac>0 fall {(stat[fall, k] > 0).mean():.2f} rise {(stat[rise, k] > 0).mean():.2f} still {(stat[still, k] > 0).mean():.2f}")
np.savez_compressed("work/c3_base.npz", c3=c3.astype(np.float32), rows=rows, keep=np.flatnonzero(keep))
