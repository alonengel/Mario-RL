"""Stair top, Mario in screen column 9 or 10, last tiles before the pit, where ch62 is silent: which bottom-row features mark this
situation and are silent without a pit?  Also their activity at ordinary pits (ground, by distance) and after pits."""
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
w = load_w()
ST, XS, MC = [], [], []
OT, OX = [], []
for call in (3, 5, 6, 7, 8, 9, 10):
    t, r = load_trace(call)
    s, valid = stacks(t)
    x = t["x_before"]
    for i in np.flatnonzero(valid & (t["step"] < 450)):
        p = s[i, 3]; ms = np.argwhere(p == 3)
        if len(ms) != 1: continue
        mr, mc = ms[0]
        if 2416 <= x[i] <= 2446 and mr == 6 and (s[i, 2] == 3).any() and np.argwhere(s[i, 2] == 3)[0][0] == 6:
            ST.append(s[i]); XS.append(x[i]); MC.append(mc)
        elif i % 4 == 0:
            OT.append(s[i]); OX.append(x[i])
ST = np.stack(ST); XS = np.array(XS); MC = np.array(MC); OT = np.stack(OT); OX = np.array(OX)
c3s = feats(w, ST)[0][:, :, 6, :]
c3o = np.concatenate([feats(w, OT[a:a + 5000])[0][:, :, 6, :] for a in range(0, len(OT), 5000)])
P = OT[:, 3]
pitany = ((OT[:, :, 11, :] == 0) & (OT[:, :, 12, :] == 0)).any(axis=(1, 2))
pitcol = (P[:, 11, :] == 0) & (P[:, 12, :] == 0)
mrow = np.array([np.argwhere(p == 3)[0][0] for p in P]); mcol = np.array([np.argwhere(p == 3)[0][1] for p in P])
gr = np.array([(mrow[i] + 1 <= 12 and P[i][mrow[i] + 1, mcol[i]] == 1) for i in range(len(P))])
first = np.where(pitcol.any(1), pitcol.argmax(1), 99); dx = np.where(first < 99, first - mcol, 99)
ordz = OX < 1500
tau = 0.2
target = ((MC == 9) & (XS >= 2428) & (XS <= 2438)) | ((MC == 10) & (XS >= 2435) & (XS <= 2442))
early = (XS <= 2423)
print("target states (col 9 x 2428-2438, col 10 x 2435-2442):", int(target.sum()), "| early top states x<=2423:", int(early.sum()))
As = c3s > tau; Ao = c3o > tau
pos = As[target].mean(0); neg = Ao[~pitany].mean(0)
score = pos - 10 * neg
idx = np.argsort(-score.ravel())[:14]
print("feature | target | top x<=2423 | no pit | ordinary pit ground dx1 / dx2 / dx3 / dx4-6 | pit behind | mean value in target")
for i in idx:
    k, C = np.unravel_index(i, score.shape)
    vo = Ao[:, k, C]
    print(f"   {k:2d}@(6,{C}) | {pos[k, C]:.2f} | {As[early][:, k, C].mean():.2f} | {neg[k, C]:.4f} | " + " / ".join(f"{vo[ordz & gr & (mrow == 10) & (dx == d_)].mean():.2f}" for d_ in (1, 2, 3))
          + f" / {vo[ordz & gr & (mrow == 10) & (dx >= 4) & (dx <= 6)].mean():.2f} | {vo[dx < 0].mean():.2f} | {c3s[target][:, k, C].mean():.2f}")
