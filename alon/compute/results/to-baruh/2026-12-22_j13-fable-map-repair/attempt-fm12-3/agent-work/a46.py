"""Static-proof falling features: for candidate features list P(active) in fully static stacks, in falling states by row (col 7),
in rising states, and in 'moving but Mario not falling' states."""
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/pool3.npz"); c3, rows, mc, gr = z["c3"], z["rows"], z["mc"], z["gr"]
Ps = []
for call in (0, 1, 2):
    t, r = load_trace(call)
    from desc import describe_all
    d = describe_all(t)
    s, valid = stacks(t)
    keep = np.flatnonzero(valid & (t["step"] < 400) & (d["mr"] >= 0))
    Ps.append(s[keep])
S = np.concatenate(Ps)
np.save("work/pool3_maps.npy", S)
r0, r1, r2, r3 = rows.T
ok = (rows >= 0).all(1); c7 = ok & (mc == 7)
static = ok & (S[:, 0] == S[:, 3]).all(axis=(1, 2)) & (S[:, 1] == S[:, 3]).all(axis=(1, 2)) & (S[:, 2] == S[:, 3]).all(axis=(1, 2))
mstill = ok & (r0 == r3) & (r1 == r3) & (r2 == r3) & gr           # Mario standing 4 frames (scene may scroll)
tau = 0.3
cand = [(11, 5, 3), (42, 5, 4), (47, 5, 3), (44, 6, 4), (12, 4, 3), (63, 3, 4), (46, 5, 4), (9, 5, 3), (54, 5, 3), (58, 6, 3), (23, 6, 4), (0, 6, 3), (24, 6, 4), (33, 6, 4), (3, 6, 3),
        (61, 4, 3), (24, 4, 4), (32, 3, 3), (8, 3, 3), (61, 3, 3), (20, 3, 4), (50, 3, 3), (55, 4, 4), (16, 4, 4), (56, 4, 4), (62, 3, 4), (22, 4, 3), (10, 4, 4),
        (63, 2, 4), (20, 2, 4), (8, 2, 3), (61, 2, 3), (63, 1, 4), (20, 1, 4), (8, 1, 3), (61, 1, 3)]
print(f"feature   | static(n={int(static.sum())}) | stand4f col7 gnd / elev | rise col7 | fall col7 by row 3..9, L1(row10) | other-col rise | other-col stand")
for k, R, C in cand:
    v = c3[:, k, R, C] > tau
    fall = " ".join(f"{v[c7 & (r2 < r3) & (r3 == r)].mean():.2f}" for r in range(3, 11))
    print(f" {k:2d}@({R},{C}) | {v[static].mean():.3f} | {v[mstill & c7 & (r3 == 10)].mean():.3f} / {v[mstill & c7 & (r3 < 10)].mean():.3f} | {v[c7 & (r2 > r3)].mean():.3f} | {fall} | "
          f"{v[ok & (mc != 7) & (r2 > r3)].mean():.3f} | {v[mstill & (mc != 7)].mean():.3f}")
