"""Inspect pixel values of frames to find a Mario detector."""
import sys
import numpy as np
from common import *

t = load_trace()
pic, ep, st, x = t["picture"], t["episode"], t["step"], t["x_before"]
e, s = int(sys.argv[1]), int(sys.argv[2])
i = np.flatnonzero((ep == e) & (st == s))[0]
p = pic[i]
vals, cnt = np.unique(p, return_counts=True)
order = np.argsort(-cnt)
print("most common values:", [(int(vals[k]), int(cnt[k])) for k in order[:25]])
r0, r1 = int(sys.argv[3]), int(sys.argv[4])
c0, c1 = int(sys.argv[5]), int(sys.argv[6])
print("rows %d-%d cols %d-%d" % (r0, r1, c0, c1))
print("     " + " ".join(f"{c:3d}" for c in range(c0, c1)))
for r in range(r0, r1):
    print(f"{r:3d}: " + " ".join(f"{int(v):3d}" for v in p[r, c0:c1]))
