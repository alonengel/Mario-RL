"""Lead of try2's greedy Left action over its best non-Left action (exact Q, g12 cache), per situation, calls 0-3
(non-random playing rows, max Q >= 5). Shows which Left choices a global veto of size V removes (lead < V).
Situations: APEX23 brakes, take-off Left (ground, x 540-590), top-edge/descent Left (air, x 620-700, not apex),
other pipe-1/2 zone (x 420-641), G1/start (x < 420), beyond pipe 3 (x >= 736) air / ground.
Usage: python work/analysis/gap23/g18_left_leads.py"""
import numpy as np
from g23lib import load, HERE, HOLDS_L

A = dict(np.load(HERE / "apex_sets.npz"))
cats = {}
for call in (0, 1, 2, 3):
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    rows, q = c["rows"], c["q"].astype(np.float64)
    g = q.argmax(1)
    play = (q.max(1) >= 5) & ~tr["random"][rows]
    lead = q[:, HOLDS_L].max(1) - q[:, ~HOLDS_L].max(1)
    x = tr["x_before"][rows]
    gnd = z["on_ground"][rows].astype(bool)
    apex = A[f"apex_{call}"][rows]
    L = play & HOLDS_L[g]
    sets = {
        "APEX23 brake": L & apex,
        "take-off Left x540-590 (gnd)": L & gnd & (x >= 540) & (x <= 590),
        "top-edge/descent x620-700 (air)": L & ~gnd & ~apex & (x >= 620) & (x <= 700),
        "other pipe-1/2 zone x420-736": L & ~apex & (x >= 420) & (x < 736) & ~(gnd & (x >= 540) & (x <= 590)) & ~(~gnd & (x >= 620) & (x <= 700)),
        "start/G1 x<420": L & (x < 420),
        "beyond pipe 3 air": L & ~gnd & (x >= 736),
        "beyond pipe 3 ground": L & gnd & (x >= 736),
    }
    for k, m in sets.items():
        cats.setdefault(k, []).append(lead[m])
print("situation                         n    lead quantiles 10/50/90   max   share < 1 / < 2 / < 3")
for k, v in cats.items():
    a = np.concatenate(v)
    if len(a) == 0:
        print(f"{k:32s} 0")
        continue
    print(f"{k:32s} {len(a):4d}  {np.quantile(a, .1):5.2f} {np.median(a):5.2f} {np.quantile(a, .9):5.2f}  {a.max():5.2f}   "
          f"{(a < 1).mean():5.1%} {(a < 2).mean():5.1%} {(a < 3).mean():5.1%}")
