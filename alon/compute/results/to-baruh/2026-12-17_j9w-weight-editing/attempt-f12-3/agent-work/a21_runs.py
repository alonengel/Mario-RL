"""Standing stretches (x constant for >= 8 decisions): static-unit levels and what ended them.  a21 CALL"""
import sys
import numpy as np
from lib import load_call, episodes, ACT

np.set_printoptions(precision=1, suppress=True, linewidth=220)
call = int(sys.argv[1])
tr, res = load_call(call)
for e, sl in episodes(tr):
    x = tr["x_before"][sl].astype(int)
    a, rnd = tr["action"][sl], tr["random"][sl]
    h = tr["hidden"][sl].astype(float)
    q = tr["q"][sl].astype(float)
    s = h[:, 349] + h[:, 322]
    n = (h > 0).sum(1)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and abs(x[j + 1] - x[i]) <= 1:
            j += 1
        if j - i + 1 >= 8:
            seg = slice(i, j + 1)
            acts = {ACT[k]: int((a[seg] == k).sum()) for k in range(12) if (a[seg] == k).sum()}
            g = q[seg, 1] - q[seg, 2]  # R minus R+A
            print(f"ep {e:2d} x={x[i]:4d} rows {i:4d}-{j:4d} len {j - i + 1:4d} s: min {s[seg].min():5.1f} q10 {np.quantile(s[seg], .1):5.1f} med {np.median(s[seg]):5.1f} q90 {np.quantile(s[seg], .9):5.1f} max {s[seg].max():5.1f} | n med {int(np.median(n[seg]))} | R-R+A med {np.median(g):5.2f} | {acts} | end: {'death' if j + 1 >= len(x) else 'moved'}")
        i = j + 1
