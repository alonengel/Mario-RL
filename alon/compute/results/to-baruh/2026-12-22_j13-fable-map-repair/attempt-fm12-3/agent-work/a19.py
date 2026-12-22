"""Analyse the counterfactual probe in Mario-relative coordinates, per parity class of Mario's newest cell.
feature = (channel k, dy, dx) with dy = 2R - r, dx = 2C - c  (centre of the conv3 cell minus Mario's newest position)."""
import sys
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/cf.npz")
meta, names = z["meta"], list(z["names"])
rel = np.load("work/cf_rel.npy")
DY = list(range(-6, 4)); DX = list(range(-3, 4))
vi = meta[:, 1]; r = meta[:, 2]; c = meta[:, 3]
isstill = vi == names.index("still")
strong_fall = np.isin(vi, [names.index(n) for n in ("fallA", "fallB", "fallC", "fallD", "fallE", "fallH", "fallI")])
weak_fall = vi == names.index("fallG")
strong_rise = np.isin(vi, [names.index(n) for n in ("riseA", "riseB", "riseC", "riseD", "riseE", "riseH")])
weak_rise = vi == names.index("riseG")
tau = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
top = int(sys.argv[2]) if len(sys.argv) > 2 else 14
for pr in (0, 1):
    for pc in (1, 0):
        cls = (r % 2 == pr) & (c % 2 == pc)
        def fr(mask):
            x = rel[mask & cls]
            return (x > tau).mean(0), x.mean(0)
        ff, fm = fr(strong_fall); rf, rm = fr(strong_rise); sf, sm = fr(isstill); wf, _ = fr(weak_fall); wr, _ = fr(weak_rise)
        valid = ~np.isnan(rel[cls][0, 0])
        print(f"\n######## Mario row parity {pr}, col parity {pc}: n fall {int((strong_fall & cls).sum())} rise {int((strong_rise & cls).sum())} still {int((isstill & cls).sum())}")
        for label, pos, neg1, neg2 in [("FALL", ff, rf, sf), ("RISE", rf, ff, sf)]:
            score = pos - np.maximum(neg1, neg2)
            score[:, ~valid] = -9
            idx = np.argsort(-score.ravel())[:top]
            print(f" {label}-selective (frac of variants with activation > {tau}):")
            for i in idx:
                k, a, b = np.unravel_index(i, score.shape)
                print(f"   ch {k:2d} dy {DY[a]:+d} dx {DX[b]:+d} | fall {ff[k, a, b]:.2f} (weak {wf[k, a, b]:.2f}) rise {rf[k, a, b]:.2f} (weak {wr[k, a, b]:.2f}) still {sf[k, a, b]:.2f} | mean fall {fm[k, a, b]:.2f} rise {rm[k, a, b]:.2f} still {sm[k, a, b]:.2f}")
