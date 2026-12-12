"""Native vs candidate dq inside stalls (x unchanged >= 12 decisions): python work/stallcmp.py CALL CAND.npz"""
import sys
import numpy as np
sys.path.insert(0, "work")
from shift_lib import dq_of
call, cand = sys.argv[1], sys.argv[2]
w = dict(np.load(cand))
t = np.load(f"log/calls/{call}/trace.npz")
Fz = np.load(f"work/feat_{call}.npz")
ep, xb, q, act = t["episode"], t["x_before"], t["q"], t["action"]
d0 = q[:, 1] - q[:, 0]
d1, _ = dq_of(w, Fz["feat"].astype(np.float32))
n = len(ep)
i = 0
print(" ep    x  len | native: mean  min  max  frac>0 | cand: mean  min  max  frac>0  | 0->1 transitions per 12 decisions (cand)")
while i < n:
    j = i
    while j + 1 < n and ep[j + 1] == ep[i] and xb[j + 1] == xb[i]:
        j += 1
    if j - i + 1 >= 12:
        s = slice(i + 3, j + 1)
        a = d1[s] > 0
        tr = ((~a[:-1]) & a[1:]).sum() / max(len(a) - 1, 1) * 12
        print(f"{ep[i]:3d} {xb[i]:5d} {j - i + 1:4d} |      {d0[s].mean():6.2f} {d0[s].min():5.2f} {d0[s].max():5.2f}  {(d0[s] > 0).mean():.2f}  |    {d1[s].mean():6.2f} {d1[s].min():5.2f} {d1[s].max():5.2f}  {(d1[s] > 0).mean():.2f}   | {tr:.1f}")
    i = j + 1
