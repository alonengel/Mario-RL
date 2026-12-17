import numpy as np, sys
sys.path.insert(0, "work")
from common import *
HOLD = np.array([0,0,1,0,1,1,0,1,0,1,0,0], bool)
for call in sys.argv[1:]:
    t, r = load_trace(call)
    ep, x, a, rnd, q = t["episode"], t["x_before"], t["action"], t["random"], t["q"]
    prev = np.r_[0, a[:-1]]; same = np.r_[False, ep[1:] == ep[:-1]]
    press = same & ~HOLD[prev] & HOLD[a] & ~rnd & (q.max(1) > 30)
    hold = same & HOLD[prev] & HOLD[a] & ~rnd & (q.max(1) > 30)
    best_nonA = np.where(HOLD[None, :], -1e9, q).max(1)
    mpress = q[press].max(1) - best_nonA[press]
    print(call, "A-press decisions (greedy, Q>30):", press.sum())
    for lo, hi in [(0, 230), (230, 260), (260, 440), (440, 620), (620, 760), (760, 1000), (1000, 1140), (1140, 3200)]:
        m = (x[press] >= lo) & (x[press] < hi)
        if m.sum(): print(f"   x {lo:4d}-{hi:4d}: n={m.sum():3d} margin over best non-A action pct25/50/75 = {np.percentile(mpress[m], [25, 50, 75]).round(2)}")
    mhold = q[hold].max(1) - best_nonA[hold]
    print("   A-hold continuation decisions:", hold.sum(), "margin pct10/25/50 =", np.percentile(mhold, [10, 25, 50]).round(2))
