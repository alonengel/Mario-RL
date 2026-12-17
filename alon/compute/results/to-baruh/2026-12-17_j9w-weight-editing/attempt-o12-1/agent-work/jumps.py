import numpy as np, sys
sys.path.insert(0, "work")
from common import *
t, r = load_trace(sys.argv[1] if len(sys.argv) > 1 else "000")
a, rnd, ep, x = t["action"], t["random"], t["episode"], t["x_before"]
HOLD = np.array([0,0,1,0,1,1,0,1,0,1,0,0], bool)
same = np.r_[False, ep[1:] == ep[:-1]]
prevA = np.r_[False, HOLD[a[:-1]]]
start = same & ~prevA & HOLD[a]          # potential jump start (A newly pressed)
print("A newly pressed:", start.sum(), " of which current random:", (start & rnd).sum(),
      " previous was random:", (start & np.r_[False, rnd[:-1]]).sum())
# Fraction of decisions with A held by greedy policy
print("greedy decisions holding A:", HOLD[a[~rnd]].mean())
# In stuck zone 600-650 and 800-850
for lo, hi in [(450, 600), (600, 650), (650, 760), (800, 900)]:
    m = same & (x >= lo) & (x < hi)
    print(lo, hi, "rows", m.sum(), "A-press", (start & m).sum(), "after random release", (start & m & np.r_[False, rnd[:-1]]).sum(),
          "greedy release->press", (start & m & ~np.r_[False, rnd[:-1]] & ~rnd).sum())
