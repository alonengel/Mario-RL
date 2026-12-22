"""Stair top, last 12 px before the pit (x 2430..2442, Mario row 6 for two frames): by Mario's screen column,
the 'pit in the next column' feature ch62 at cells (6,4), (6,5), (6,6), and whether the recorded network jumped."""
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
w = load_w()
ST, XS, MC, AC = [], [], [], []
J = [2, 4, 5, 7, 9]
for call in (3, 5, 6, 7, 8, 9, 10):
    t, r = load_trace(call)
    s, valid = stacks(t)
    x = t["x_before"]
    for i in np.flatnonzero(valid & (x >= 2416) & (x <= 2446)):
        p = s[i, 3]; ms = np.argwhere(p == 3)
        if len(ms) != 1: continue
        mr, mc = ms[0]
        if mr == 6 and (s[i, 2] == 3).any() and np.argwhere(s[i, 2] == 3)[0][0] == 6:
            ST.append(s[i]); XS.append(x[i]); MC.append(mc); AC.append(int(t["q"][i].argmax() in J))
ST = np.stack(ST); XS = np.array(XS); MC = np.array(MC); AC = np.array(AC)
c3, _ = feats(w, ST)
print("x-bin / Mario col: n | ch62@(6,4) P(>0.2) mean | ch62@(6,5) | ch62@(6,6) | recorded P(A greedy)")
for lo, hi in ((2416, 2429), (2430, 2434), (2435, 2438), (2439, 2442), (2443, 2446)):
    for c in (7, 8, 9, 10):
        m = (XS >= lo) & (XS <= hi) & (MC == c)
        if m.sum() < 3: continue
        print(f"  x {lo}-{hi} col {c}: n={int(m.sum()):3d} | " + " | ".join(f"{np.mean(c3[m, 62, 6, C] > 0.2):.2f} {c3[m, 62, 6, C].mean():.2f}" for C in (4, 5, 6)) + f" | {AC[m].mean():.2f}")
