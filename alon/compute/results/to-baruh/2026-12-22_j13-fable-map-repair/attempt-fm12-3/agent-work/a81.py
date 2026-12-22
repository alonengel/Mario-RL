"""Stair-top edge: conv3 features of the bottom cells that are on while Mario stands on the top of the second staircase with the pit
1-2 columns ahead, and what the same features do at the ordinary pits and elsewhere.  Calls 5-8."""
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
w = load_w()
ST, XS, OTH, OX = [], [], [], []
for call in (5, 6, 7, 8):
    t, r = load_trace(call)
    s, valid = stacks(t)
    x = t["x_before"]
    for i in np.flatnonzero(valid & (t["step"] < 450)):
        p = s[i, 3]; ms = np.argwhere(p == 3)
        if len(ms) != 1: continue
        mr, mc = ms[0]
        top = (2416 <= x[i] <= 2441) and mr == 6 and (s[i, 2] == 3).any() and np.argwhere(s[i, 2] == 3)[0][0] == 6
        if top:
            ST.append(s[i]); XS.append(x[i])
        elif i % 3 == 0:
            OTH.append(s[i]); OX.append(x[i])
ST = np.stack(ST); XS = np.array(XS); OTH = np.stack(OTH); OX = np.array(OX)
c3s, _ = feats(w, ST); c3o = np.concatenate([feats(w, OTH[a:a + 5000])[0] for a in range(0, len(OTH), 5000)])
P = OTH[:, 3]
pitcol = (P[:, 11, :] == 0) & (P[:, 12, :] == 0)
mrow = np.array([np.argwhere(p == 3)[0][0] for p in P]); mcol = np.array([np.argwhere(p == 3)[0][1] for p in P])
gr = np.array([(mrow[i] + 1 <= 12 and P[i][mrow[i] + 1, mcol[i]] == 1) for i in range(len(P))])
first = np.where(pitcol.any(1), pitcol.argmax(1), 99)
dx = np.where(first < 99, first - mcol, 99)
edge = XS >= 2424
print("stair-top states:", len(ST), "| with the pit in the next column (x>=2424):", int(edge.sum()), "| other states:", len(OTH))
tau = 0.3
As = c3s > tau; Ao = c3o > tau
pos = As[edge].mean(0)
nopit = (first == 99)
neg = np.maximum(Ao[nopit & gr].mean(0), Ao[nopit & ~gr].mean(0))
score = pos - 5 * neg
idx = np.argsort(-score.ravel())[:16]
print("feature | stair top, pit next col | stair top x<2424 (pit 2 cols) | no pit: ground / air | ordinary pit on ground at dx 1, 2, 3, 4-5 | pit ahead, in air dx<=2 | mean value at stair edge")
for i in idx:
    k, R, C = np.unravel_index(i, score.shape)
    vo = Ao[:, k, R, C]
    ordp = (OX < 1500)
    line = " ".join(f"{vo[ordp & gr & (mrow == 10) & (dx == d_)].mean():.2f}" for d_ in (1, 2, 3)) + f" {vo[ordp & gr & (mrow == 10) & (dx >= 4) & (dx <= 5)].mean():.2f}"
    print(f"   {k:2d}@({R},{C}) | {pos[k, R, C]:.2f} | {As[~edge][:, k, R, C].mean():.2f} | {vo[nopit & gr].mean():.3f} / {vo[nopit & ~gr].mean():.3f} | {line} | {vo[~gr & (dx <= 2)].mean():.2f} | {c3s[edge][:, k, R, C].mean():.2f}")
