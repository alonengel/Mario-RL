"""Where do the falling units fire while Mario stands still on something elevated? split by Mario column, show the commonest maps."""
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/pool3.npz"); c3, rows, mc, gr = z["c3"], z["rows"], z["mc"], z["gr"]
Ds, Ps, Ss = [], [], []
for call in (0, 1, 2):
    t, r = load_trace(call); d = describe_all(t)
    s, valid = stacks(t)
    keep = np.flatnonzero(valid & (t["step"] < 400) & (d["mr"] >= 0))
    Ds.append({k: v[keep] for k, v in d.items()}); Ps.append(s[keep])
d = {k: np.concatenate([x[k] for x in Ds]) for k in Ds[0]}
S = np.concatenate(Ps)
r0, r1, r2, r3 = rows.T
ok = (rows >= 0).all(1)
def f(ch, R, C): return c3[:, ch, R, C]
G63 = sum(f(63, R, 4) for R in range(4)); G20 = sum(f(20, R, 4) for R in range(4))
FALL7 = f(11, 5, 3) + f(42, 5, 4) + f(47, 5, 3) + f(12, 4, 3) + f(63, 3, 4) + f(44, 6, 4)
GEN = G63 + G20
st4 = ok & gr & (r2 == r3) & (r1 == r3) & (r0 == r3)
for name, v in (("GEN=G63+G20", GEN), ("FALL7", FALL7)):
    print(f"\n{name}: standing still 4 frames, by Mario column: n, P(>1), P(>2)")
    for c in range(0, 11):
        for lab, m in (("ground row10", st4 & (r3 == 10) & (mc == c)), ("elevated", st4 & (r3 < 10) & (mc == c))):
            if m.sum() >= 10:
                print(f"   col {c:2d} {lab:12s} n={int(m.sum()):4d} P(>1) {np.mean(v[m] > 1):.2f} P(>2) {np.mean(v[m] > 2):.2f}")
    m = st4 & (mc == 7) & (v > 1)
    print(f"  col-7 standing states with {name} > 1: {int(m.sum())}; commonest newest maps:")
    keys = {}
    for i in np.flatnonzero(m):
        keys.setdefault(S[i, 3].tobytes(), []).append(i)
    for idxs in sorted(keys.values(), key=len, reverse=True)[:3]:
        i = idxs[0]
        print(f"   x{len(idxs)}  value {v[i]:.2f}  wall_dx {d['wall_dx'][i]} e_dx {d['e_dx'][i]}")
        print(show(S[i, 3]))
