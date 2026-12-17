"""Where (x buckets) is greedy action A chosen, split into still / non-still, with margins to some alternatives.
python where.py CALLDIR ACTION [ALT ...]"""
import sys
from collections import Counter

import numpy as np

S = ["0", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "D", "U"]
d, a = sys.argv[1], int(sys.argv[2])
alts = [int(s) for s in sys.argv[3:]]
t = np.load(f"{d}/trace.npz")
ep, xb, q, act, rnd = t["episode"], t["x_before"], t["q"], t["action"], t["random"]
prv = np.full(len(ep), -1)
prv[1:] = np.where(ep[1:] == ep[:-1], xb[:-1], -1)
still = prv == xb
m = (act == a) & ~rnd
for name, mm in (("still", m & still), ("not still", m & ~still)):
    c = Counter(int(x) // 50 * 50 for x in xb[mm])
    print(f"{S[a]} chosen ({name}): {mm.sum()}  by x: {sorted(c.items())}")
    for b in alts:
        mg = q[mm, a] - q[mm, b]
        if len(mg):
            print(f"    margin over {S[b]}: median {np.median(mg):.2f}  p10 {np.percentile(mg, 10):.2f}  p90 {np.percentile(mg, 90):.2f}  frac<0.5 {np.mean(mg < 0.5):.1%}  frac<1 {np.mean(mg < 1):.1%}")
