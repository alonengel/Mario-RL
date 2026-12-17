"""Where does the greedy policy choose left actions (6-9) in playing mode (max Q >= 5)? Usage: python left_usage.py CALL"""
import sys
import numpy as np
from util import load_call, NAMES

call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
res, tr = load_call(call)
z = dict(np.load(f"work/analysis/state/state_{call:03d}.npz"))
q, act, rnd, xb = tr["q"], tr["action"], tr["random"], tr["x_before"]
greedy = q.argmax(1)
play = q.max(1) >= 5
left = np.isin(greedy, [6, 7, 8, 9])
print("playing rows", play.sum(), " greedy-left in playing", (left & play).sum())
og = z["on_ground"].astype(bool)
air = z["airborne"].astype(bool)
for lo, hi in [(0, 200), (200, 330), (330, 600), (600, 760), (760, 950), (950, 1300), (1300, 4000)]:
    m = play & (xb >= lo) & (xb < hi)
    if m.sum() == 0:
        continue
    l = m & left
    print(f"x {lo:4d}-{hi:4d}: playing {m.sum():5d}  left {l.sum():4d} ({l.sum()/m.sum()*100:4.1f}%)  "
          f"in air {(l & air).sum():3d} on ground {(l & og).sum():3d} | "
          + " ".join(f"{NAMES[a]}:{(l & (greedy == a)).sum()}" for a in (6, 7, 8, 9)))
# gap of the left choice over the best right action
right = [1, 2, 3, 4]
m = play & left
g = q[m].max(1) - q[m][:, right].max(1)
print("gap of left greedy over best right action: quantiles", np.quantile(g, [0.1, 0.25, 0.5, 0.75, 0.9]).round(3))
