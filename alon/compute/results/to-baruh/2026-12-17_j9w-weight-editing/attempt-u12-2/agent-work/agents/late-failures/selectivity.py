"""Selectivity of candidate 'stuck' units: activation in states where R+A+B SHOULD win (deep-stuck near pipes,
pipe-4 approach) vs states where the base greedy action is a jump-enabling release (no-A action) in normal mode."""
import numpy as np

from common import load, HAS_A

d = load()
ep, x, q, act, rnd, H, rmax = d["ep"], d["x"], d["q"], d["act"], d["rnd"], d["H"], d["rmax"]
mq = q.max(1)
ab = q.argmax(1)
deficit = mq - q[:, 4]
noA = ~HAS_A[ab]
D1 = (mq < 10) & (x >= 600) & (x < 905)                      # stuck at / between pipes 3 and 4
D2 = (rmax < 905) & (x >= 840) & (x <= 900) & (mq >= 10) & (ab != 4)  # pipe-4 approach, R+A+B not chosen
D3 = (mq < 10) & (x >= 400) & (x < 600)                      # stuck around pipes 1-2
U1 = (mq >= 40) & noA & (deficit > 0)                        # normal states where a release (no-A) is chosen
U2 = (mq >= 20) & (mq < 40) & noA & (deficit > 0)
for u in (349, 367, 379, 322, 432):
    print(f"unit {u}:")
    for nm, m in (("D1 stuck p3/p4", D1), ("D2 p4 approach", D2), ("D3 stuck p1/p2", D3), ("U1 Q>=40 release", U1), ("U2 Q20-40 release", U2)):
        v = H[m, u]
        print(f"   {nm:18s} n={m.sum():5d} act p10 {np.percentile(v,10):6.2f} p50 {np.median(v):6.2f} p90 {np.percentile(v,90):6.2f} "
              f"max {v.max():6.2f} frac>0 {np.mean(v>0):.2f}")
for nm, m in (("D1", D1), ("D2", D2), ("D3", D3), ("U1", U1), ("U2", U2)):
    print(f"{nm}: R+A+B deficit p10 {np.percentile(deficit[m],10):.2f} p50 {np.median(deficit[m]):.2f} p90 {np.percentile(deficit[m],90):.2f} "
          f"p99 {np.percentile(deficit[m],99):.2f} max {deficit[m].max():.2f}")
