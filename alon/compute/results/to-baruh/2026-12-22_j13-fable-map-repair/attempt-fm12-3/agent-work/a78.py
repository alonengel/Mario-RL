"""Second 'low' release unit for screen columns 9-11 (the first one shifted one cell to the right):
LOWb = ReLU(ch11@(5,5) + 0.5*ch42@(5,5) - theta).  Activation by Mario column and situation; frozen standing maps."""
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
w = load_w()
SS = []
for call in (3, 4, 5, 6, 7):
    t, r = load_trace(call)
    s, valid = stacks(t)
    SS.append(s[np.flatnonzero(valid & (t["step"] < 450))])
S = np.concatenate(SS); del SS
keep = np.array([all((S[i, f] == 3).sum() == 1 for f in range(4)) for i in range(len(S))])
S = S[keep]
pos = np.array([[np.argwhere(S[i, f] == 3)[0] for f in range(4)] for i in range(len(S))])
r0, r1, r2, r3 = pos[:, :, 0].T; mc = pos[:, 3, 1]
P = S[:, 3]
gr = np.array([(r3[i] + 1 <= 12 and P[i][r3[i] + 1, mc[i]] == 1) for i in range(len(S))])
c3 = np.concatenate([feats(w, S[a:a + 5000])[0][:, :, 5, :] for a in range(0, len(S), 5000)])      # only cell row 5
fz = np.load("work/freeze.npz"); f3, fcol, frow, fmaps = fz["c3"].astype(np.float32), fz["mcol"], fz["mrow"], fz["maps"]
fwall = np.array([(fcol[i] + 1 <= 15 and fmaps[i][frow[i], fcol[i] + 1] == 1) for i in range(len(fmaps))])
low = np.maximum(c3[:, 11, 3] + c3[:, 11, 4] + 0.5 * c3[:, 42, 4] - 0.7, 0)
for name, pre, fpre, th in (("LOWb = 11@(5,5) + 0.5*42@(5,5), theta 0.7", c3[:, 11, 5] + 0.5 * c3[:, 42, 5], f3[:, 11, 5, 5] + 0.5 * f3[:, 42, 5, 5], 0.7),
                            ("LOWb theta 1.0", c3[:, 11, 5] + 0.5 * c3[:, 42, 5], f3[:, 11, 5, 5] + 0.5 * f3[:, 42, 5, 5], 1.0)):
    a = np.maximum(pre - th, 0); fa = np.maximum(fpre - th, 0)
    print(f"\n{name}: frozen standing maps active {int((fa > 0).sum())}/{len(fa)} (wall ahead {int(((fa > 0) & fwall).sum())}), by Mario col {np.bincount(fcol[fa > 0], minlength=12)}")
    for c in (7, 8, 9, 10, 11):
        cc = mc == c
        line = []
        for cn, m in (("stand gnd", cc & gr & (r3 == 10) & (r2 == 10) & (r1 == 10)), ("stand elev", cc & gr & (r3 < 10) & (r2 == r3) & (r1 == r3)), ("rise 7-9", cc & (r2 > r3) & (r3 >= 7)), ("rise <=6", cc & (r2 > r3) & (r3 <= 6)),
                      ("fall 8", cc & (r2 < r3) & (r3 == 8)), ("fall 9", cc & (r2 < r3) & (r3 == 9)), ("touch", cc & (r2 < r3) & (r3 == 10) & gr), ("L2", cc & gr & (r3 == 10) & (r2 == 10) & (r1 < 10))):
            if m.sum() < 5:
                line.append(f"{cn} --"); continue
            line.append(f"{cn} {np.mean(a[m] > 0):.2f}/{a[m].mean():.2f} [old {np.mean(low[m] > 0):.2f}] n{int(m.sum())}")
        print(f"  col {c}: " + " | ".join(line))
