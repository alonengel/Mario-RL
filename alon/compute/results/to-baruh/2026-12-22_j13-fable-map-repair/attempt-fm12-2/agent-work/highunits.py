"""Units that tell how high Mario is: on-rate by Mario's row (awake states), from a trace."""
import sys

import numpy as np

from lib import load
from phases import setup

np.set_printoptions(linewidth=220, precision=2, suppress=True)
call = int(sys.argv[1]) if len(sys.argv) > 1 else 2
f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
h = t["hidden"]
non = (h > 0.05).sum(1)
ok = valid & L["ok"] & (non >= 20)
row = L["row"]
high = ok & (row <= 3)
mid = ok & (row >= 4) & (row <= 5)
low = ok & (row >= 6)
rise_low = ok & (rk >= 0) & (row >= 5)
print("n high (rows 0-3)", high.sum(), "mid (4-5)", mid.sum(), "low (6+)", low.sum(), "rising at rows 5+", rise_low.sum())
th = 0.5
on = lambda m: (h[m] > th).mean(0)
score = on(high) - np.maximum(on(low), on(rise_low))
print("unit | on-rate by row 0..10 | mean act high / mid / low")
for u in np.argsort(-score)[:16]:
    byrow = " ".join(f"{np.mean(h[ok & (row == r), u] > th):.2f}" if (ok & (row == r)).sum() > 3 else " -- " for r in range(11))
    print(f"{u:4d} | {byrow} | {h[high, u].mean():6.2f} {h[mid, u].mean():6.2f} {h[low, u].mean():6.2f}")
print("the rising units, same table:")
for u in [277, 289, 254, 503, 469, 402, 318, 113, 141]:
    byrow = " ".join(f"{np.mean(h[ok & (row == r), u] > th):.2f}" if (ok & (row == r)).sum() > 3 else " -- " for r in range(11))
    print(f"{u:4d} | {byrow} | {h[high, u].mean():6.2f} {h[mid, u].mean():6.2f} {h[low, u].mean():6.2f}")
print("n by row:", [int((ok & (row == r)).sum()) for r in range(11)])
