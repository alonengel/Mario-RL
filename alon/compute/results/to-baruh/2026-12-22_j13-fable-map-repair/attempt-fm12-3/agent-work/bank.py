"""Hand-designed detector banks on conv3 features.
A bank is a list of terms (channel, weight, Rmin, Rmax); a unit at cell (R, C) computes
    ReLU( sum_terms weight * c3[channel, R, C] * [Rmin <= R <= Rmax]  - theta )
for every C in the given column range.  bank_output = sum of the units (what Linear 8 would see with equal weights)."""
import numpy as np


def bank_units(c3, terms, theta, cols=range(8)):
    """c3: (N,64,7,8) -> unit activations (N, 7, len(cols))"""
    N = c3.shape[0]
    pre = np.zeros((N, 7, 8), np.float32)
    for ch, wt, r0, r1 in terms:
        pre[:, r0:r1 + 1, :] += wt * c3[:, ch, r0:r1 + 1, :]
    u = np.maximum(pre - theta, 0)
    return u[:, :, list(cols)]


def report(name, out, classes):
    print(f"-- {name}")
    for cname, m in classes.items():
        o = out[m]
        if len(o) == 0:
            continue
        print(f"   {cname:14s} n={len(o):5d} frac>0 {np.mean(o > 0):.3f}  frac>0.5 {np.mean(o > 0.5):.3f}  frac>1 {np.mean(o > 1):.3f}  frac>2 {np.mean(o > 2):.3f}  mean {o.mean():.2f}  p50 {np.percentile(o, 50):.2f} p90 {np.percentile(o, 90):.2f}")
