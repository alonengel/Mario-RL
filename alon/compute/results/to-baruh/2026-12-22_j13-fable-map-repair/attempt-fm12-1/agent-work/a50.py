import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
for call in sys.argv[1:]:
    t, r = load(call); L = labels(t)
    x = t["x_before"]; ep = t["episode"]; act = t["action"]
    print(f"call {call}: episodes with Mario at screen column 0-1 after x>300 (decisions there, x range, what happened)")
    for e in range(30):
        m = (ep==e)&(L["mc"]<=1)&(L["mc"]>=0)&(x>300)
        if m.sum() >= 3:
            idx = np.flatnonzero(m)
            last = np.flatnonzero(ep==e)[-1]
            print(f"   ep{e:2d}: {m.sum():4d} decisions at col 0-1, x {x[idx].min()}-{x[idx].max()}, actions {np.bincount(act[idx], minlength=12)}, episode end {r['episodes'][e]['max_x']} {r['episodes'][e]['end']}, final x {x[last]}")
