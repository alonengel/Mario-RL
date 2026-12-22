"""Stair-top: candidate edge features by Mario's x on the top (where exactly do they switch on?)."""
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
w = load_w()
ST, XS, MC = [], [], []
for call in (3, 5, 6, 7, 8):
    t, r = load_trace(call)
    s, valid = stacks(t)
    x = t["x_before"]
    for i in np.flatnonzero(valid & (x >= 2400) & (x <= 2446)):
        p = s[i, 3]; ms = np.argwhere(p == 3)
        if len(ms) != 1: continue
        mr, mc = ms[0]
        if mr == 6 and (s[i, 2] == 3).any() and np.argwhere(s[i, 2] == 3)[0][0] == 6:
            ST.append(s[i]); XS.append(x[i]); MC.append(mc)
ST = np.stack(ST); XS = np.array(XS); MC = np.array(MC)
c3, _ = feats(w, ST)
static = (ST[:, 0] == ST[:, 3]).all(axis=(1, 2)) & (ST[:, 2] == ST[:, 3]).all(axis=(1, 2))
cands = [(62, 6, 4), (24, 6, 6), (24, 6, 5), (62, 6, 5), (20, 4, 6), (31, 4, 6), (14, 5, 6), (47, 6, 6), (35, 6, 6), (58, 6, 5), (0, 6, 5), (23, 6, 5), (52, 6, 5), (58, 6, 4), (0, 6, 4), (23, 6, 4), (24, 6, 4)]
bins = [(2400, 2415), (2416, 2423), (2424, 2429), (2430, 2434), (2435, 2438), (2439, 2442), (2443, 2446)]
print("n per x bin:", [int(((XS >= a) & (XS <= b)).sum()) for a, b in bins], "| Mario col by bin:", [sorted(set(MC[(XS >= a) & (XS <= b)])) for a, b in bins], "| static share:", [round(float(static[(XS >= a) & (XS <= b)].mean()), 2) for a, b in bins])
print("feature | P(>0.3) / mean value per x bin " + " ".join(f"{a}-{b}" for a, b in bins))
for k, R, C in cands:
    v = c3[:, k, R, C]
    print(f"  {k:2d}@({R},{C}) | " + " | ".join(f"{np.mean(v[(XS >= a) & (XS <= b)] > 0.3):.2f}/{v[(XS >= a) & (XS <= b)].mean():.2f}" for a, b in bins))
