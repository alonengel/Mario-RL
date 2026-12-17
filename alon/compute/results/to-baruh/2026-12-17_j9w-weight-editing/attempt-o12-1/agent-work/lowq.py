import numpy as np, sys
sys.path.insert(0, "work")
from common import *
t, r = load_trace(sys.argv[1] if len(sys.argv) > 1 else "000")
q, x, a, rnd, ep = t["q"], t["x_before"], t["action"], t["random"], t["episode"]
mq = q.max(1)
low = mq < 15
print("rows with max Q < 15:", low.sum(), "of", len(q))
for lo in range(0, 3200, 50):
    m = (x >= lo) & (x < lo + 50)
    if not m.any(): continue
    ml = m & low
    if ml.sum() == 0: continue
    c = np.bincount(a[ml & ~rnd], minlength=12)
    print(f"x {lo:4d}-{lo+50:4d}: rows {m.sum():5d} lowQ {ml.sum():5d} eps {len(set(ep[ml])):2d}  ", " ".join(f"{n}={k}" for n, k in zip(NAMES, c) if k))
