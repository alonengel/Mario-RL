"""Matched contrast in front of tall pipes: LOW rising (take-off+1..3, feet rows 55..71) vs LOW falling
(descending, feet rows 55..71, not landing-on-top), same x zones [650,716] / [826,892].
Usage: python matched_vel.py CALL
Prints units with the largest effect size and their values, plus the per-row values of the best ones."""
import sys
import numpy as np
from common import load, base, SHORT, HERE

call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
res, tr, z = load(call)
w = base()
W9 = w["9.weight"].astype(np.float64)
H = tr["hidden"].astype(np.float64)
xb = tr["x_before"]
K = dict(np.load(HERE / f"ksince_{call:03d}.npz"))
ks = K["ksince"]
og = z["on_ground"].astype(bool)
dy = z["dy"]
rb = z["mario_row_bottom"]
zone = ((xb >= 650) & (xb <= 716)) | ((xb >= 826) & (xb <= 892))
low = (rb >= 55) & (rb <= 71)
rise = zone & low & (ks >= 1) & (ks <= 3) & (dy < 0)
fall = zone & low & ~og & (dy >= 2)
print("rise rows", rise.sum(), "fall rows", fall.sum())
mr, mf = H[rise].mean(0), H[fall].mean(0)
sp = np.sqrt((H[rise].var(0) + H[fall].var(0)) / 2) + 1e-6
d = (mr - mf) / sp
nonA = [0, 1, 3, 6, 8, 10, 11]
push = W9[4] - W9[nonA].mean(0)
o = np.argsort(-np.abs(d))
for u in o[:16]:
    # overlap: fraction of rise rows above the max of fall rows etc.
    print(f" {u:4d} d {d[u]:+.2f} rise mean {mr[u]:6.2f} [min {H[rise][:, u].min():5.1f} max {H[rise][:, u].max():5.1f}] "
          f"fall mean {mf[u]:6.2f} [min {H[fall][:, u].min():5.1f} max {H[fall][:, u].max():5.1f}] | RAB-nonA {push[u]:+.3f}")
best = list(o[:6])
print("\nper-row values (R = rising, F = falling):")
for tag, m in (("R", rise), ("F", fall)):
    for i in np.flatnonzero(m):
        print(f" {tag} ep {tr['episode'][i]:2d} s {tr['step'][i]:4d} x {xb[i]:4d} row {rb[i]:3d} dy {dy[i]:3.0f} act {SHORT[tr['action'][i]]:3s} a_pref {z['a_pref'][i]:+5.2f} | "
              + " ".join(f"{u}:{H[i, u]:5.1f}" for u in best) + f" | 153:{H[i,153]:5.1f}")
