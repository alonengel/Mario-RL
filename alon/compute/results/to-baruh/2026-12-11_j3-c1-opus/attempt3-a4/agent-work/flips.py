"""Effect of a hand-made change of the per-unit dQ weights on the recorded decisions (exact for 9.* edits).
Usage: flips.py CALL 'unit:newdiff,unit:newdiff' [bias_shift]
Reports greedy decisions whose action would flip, grouped by x region; only non-random decisions."""
import sys, numpy as np
sys.path.insert(0, "<packet>/work")
from contrib import load, d, db
t = load(sys.argv[1])
dd = d.copy()
for item in sys.argv[2].split(","):
    if item:
        u, v = item.split(":")
        dd[int(u)] = float(v)
shift = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
new = t["h"] @ dd + db + shift
old = t["h"] @ d + db
# sanity: old should match recorded dq
assert np.abs(old - t["dq"]).max() < 0.05, np.abs(old - t["dq"]).max()
nr = ~t["random"].astype(bool)
a_old = (old > 0).astype(int); a_new = (new > 0).astype(int)
flip = nr & (a_old != a_new)
x = t["x_before"]
print(f"non-random decisions {nr.sum()}, flips {flip.sum()} ({flip.sum()/nr.sum():.1%}): 0->1 {(flip & (a_old==0)).sum()}, 1->0 {(flip & (a_old==1)).sum()}")
regions = [(0, 400, "start..goomba1"), (400, 960, "pipes/goombas"), (960, 1150, "pit1"), (1150, 1300, "after pit1"),
           (1300, 1440, "pit2"), (1440, 1700, "goombas~1500"), (1700, 2100, "1700-2100"), (2100, 3200, "late")]
for lo, hi, name in regions:
    m = flip & (x >= lo) & (x < hi)
    mm = nr & (x >= lo) & (x < hi)
    print(f"  {name:15s} x[{lo},{hi}): {m.sum():4d} flips of {mm.sum():5d}  (0->1 {(m & (a_old==0)).sum()}, 1->0 {(m & (a_old==1)).sum()})")
if len(sys.argv) > 4:
    lo, hi = int(sys.argv[4]), int(sys.argv[5])
    for i in np.flatnonzero(flip & (x >= lo) & (x < hi)):
        print(f"    ep{t['episode'][i]:2d} x{x[i]} prev{t['prev'][i]} {a_old[i]}->{a_new[i]} dQ {old[i]:+.2f} -> {new[i]:+.2f}")
