"""Per-unit decomposition of Q[R+A] - Q[X] in the two main stuck clusters, and of Q[R+A+B] - Q[R+A]."""
import numpy as np
from common import NAMES
from evaltool import data

d = data()
w = d["w"]
W9, b9 = w["9.weight"], w["9.bias"]
x = d["x"]
Qb, Hb = d["Qb"], d["Hb"]
mq = Qb.max(1)
gb = Qb.argmax(1)
alive = np.flatnonzero((Hb > 0).any(0))
for nm, lo, hi in [("608-640 on pipe2 / left edge", 601, 641), ("760-830 left edge p3-p4", 760, 831), ("712-725 pipe3 front", 712, 726)]:
    m = (mq < 5) & (x >= lo) & (x < hi)
    cnt = np.bincount(gb[m], minlength=12)
    print(f"\n=== {nm}: n={m.sum()}  greedy {dict((NAMES[a], int(cnt[a])) for a in np.argsort(-cnt) if cnt[a])}")
    for a2 in [a for a in np.argsort(-cnt)[:3] if cnt[a]] + [4]:
        if a2 == 2:
            continue
        dw = W9[2] - W9[a2]
        c = (Hb[m][:, alive] * dw[alive]).mean(0)
        tot = c.sum() + b9[2] - b9[a2]
        o = np.argsort(c)
        print(f"  Q[R+A]-Q[{NAMES[a2]}] mean {tot:+.3f} (bias {b9[2]-b9[a2]:+.3f}); most negative: "
              + ", ".join(f"{alive[i]}:{c[i]:+.2f}" for i in o[:6]) + " | most positive: " + ", ".join(f"{alive[i]}:{c[i]:+.2f}" for i in o[::-1][:6]))
# after the V1 edit: lead of R+A over the runner-up in stuck states
U = [322, 349, 367, 379]
W9n = W9.copy()
W9n[2, U] += np.float32(0.05)
Qn = Hb @ W9n.T + b9
st = mq < 5
srt = np.sort(Qn[st], 1)
lead = Qn[st, 2] - np.where(Qn[st].argmax(1) == 2, srt[:, -2], srt[:, -1])
print("\nV1 (W9[R+A,{322,349,367,379}] += 0.05): lead of R+A over best other action in stuck states:")
print("  p1 %.2f p5 %.2f p10 %.2f median %.2f   frac lead>0 %.3f  frac lead>0.5 %.3f  frac lead>1 %.3f" % (
    *np.percentile(lead, [1, 5, 10, 50]), (lead > 0).mean(), (lead > 0.5).mean(), (lead > 1).mean()))
for nm, lo, hi in [("608-640", 601, 641), ("760-830", 760, 831), ("712-725", 712, 726), ("888-900", 888, 901), ("483-560", 480, 561)]:
    mm = (x[st] >= lo) & (x[st] < hi)
    print(f"  {nm}: median lead {np.median(lead[mm]):.2f}, p10 {np.percentile(lead[mm], 10):.2f}, frac>0 {(lead[mm] > 0).mean():.3f}")
