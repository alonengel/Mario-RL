"""z37 and F0 = f781+f2692+f2693 at the level-start near-miss states and in the pit zones (s2 network)."""
import numpy as np

from common import feats, net, pre, trace

w = net("s2")
f, ex, _ = feats(0)
z = pre(w, f)[:, 37]
F0 = f[:, 781] + f[:, 2692] + f[:, 2693]
t = trace(0)
x = t["x_before"]
for e, s in ((28, 52), (20, 36), (24, 21), (19, 21), (15, 19), (19, 22)):
    i = np.flatnonzero((t["episode"] == e) & (t["step"] == s))[0]
    print(f"c0 e{e} s{s} x {x[i]}: z37 {z[i]:.2f} F0 {F0[i]:.2f} (f781 {f[i, 781]:.2f} f2692 {f[i, 2692]:.2f} f2693 {f[i, 2693]:.2f})")
m = (x < 250)
hi = m & (z > 11)
print(f"level start x<250: states with z37>11: {hi.sum()}, their F0: min {F0[hi].min():.2f} p10 {np.percentile(F0[hi], 10):.2f} median {np.median(F0[hi]):.2f}")
allz, allF0, allx = [], [], []
for c in (0, 1, 2):
    ff, _, _ = feats(c)
    allz.append(pre(w, ff)[:, 37])
    allF0.append(ff[:, 781] + ff[:, 2692] + ff[:, 2693])
    allx.append(trace(c)["x_before"])
allz, allF0, allx = (np.concatenate(v) for v in (allz, allF0, allx))
for lo, hi_ in ((1000, 1150), (1300, 1440)):
    m = (allx >= lo) & (allx <= hi_) & (allz > 13)
    print(f"pit zone x {lo}-{hi_}, states with z37>13: {m.sum()}, F0 median {np.median(allF0[m]):.2f} p90 {np.percentile(allF0[m], 90):.2f} max {allF0[m].max():.2f}")
