"""Analysis: for a hand-chosen bias shift on A-actions, count press/hold decisions that would flip, by x region."""
import numpy as np, sys
sys.path.insert(0, "work")
from common import *

HOLD = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
wpath = sys.argv[1]
shifts = dict()
for item in sys.argv[2].split(","):
    k, v = item.split(":")
    shifts[int(k)] = float(v)
w = dict(np.load(wpath))
regions = [(0, 230), (230, 330), (330, 600), (600, 760), (760, 1000), (1000, 1200), (1200, 3200)]
res = dict()
for call in ("000", "001", "002"):
    t, r = load_trace(call)
    F = np.load(f"work/F_{call}.npy")
    ok = np.load(f"work/ok_{call}.npy")
    Q, H = head(w, F)
    Q2 = Q.copy()
    for k, v in shifts.items():
        Q2[:, k] += v
    ep, x, a, rnd = t["episode"], t["x_before"], t["action"], t["random"]
    prev = np.r_[0, a[:-1]]
    same = np.r_[False, ep[1:] == ep[:-1]]
    g1, g2 = Q.argmax(1), Q2.argmax(1)
    for lo, hi in regions:
        m = ok & same & (x >= lo) & (x < hi) & (Q.max(1) > 15)
        press = m & ~HOLD[prev] & HOLD[g1]
        hold = m & HOLD[prev] & HOLD[g1]
        fp = press & ~HOLD[g2]
        fh = hold & ~HOLD[g2]
        key = (lo, hi)
        old = res.get(key, (0, 0, 0, 0))
        res[key] = (old[0] + int(press.sum()), old[1] + int(fp.sum()), old[2] + int(hold.sum()), old[3] + int(fh.sum()))
for (lo, hi), (np_, fp, nh, fh) in res.items():
    print(f"x {lo:4d}-{hi:4d}: presses {np_:4d} -> would not press {fp:4d} ({fp / max(1, np_):.0%}) | holds {nh:4d} -> would release {fh:4d} ({fh / max(1, nh):.0%})")
