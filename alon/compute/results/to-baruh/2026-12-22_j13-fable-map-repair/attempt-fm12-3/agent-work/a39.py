"""Offline simulation on pooled recorded states: rise bonus (step 1) and/or the new 'coming down near the ground' unit.
Reports P(greedy action contains A) per state class."""
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/pool.npz"); c3, rows, mc, gr, pit, en = z["c3"], z["rows"], z["mc"], z["gr"], z["pit"], z["en"]
w = load_w(); W8, b8 = w["8.weight"], w["8.bias"]
Hs, Ds = [], []
for call in (0, 1):
    t, r = load_trace(call); d = describe_all(t)
    s, valid = stacks(t)
    keep = np.flatnonzero(valid & (t["step"] < 400) & (d["mr"] >= 0))
    Hs.append(t["hidden"][keep]); Ds.append({k: v[keep] for k, v in d.items()})
H = np.concatenate(Hs); d = {k: np.concatenate([x[k] for x in Ds]) for k in Ds[0]}
Qb = H @ W8.T + b8
r0, r1, r2, r3 = rows.T
ok = (rows >= 0).all(1); c7 = ok & (mc == 7)
J = [2, 4, 5, 7, 9]
cls = {
 "F9": c7 & (r3 == 9) & (r2 < 9), "F8": c7 & (r3 == 8) & (r2 < 8), "F7": c7 & (r3 == 7) & (r2 < 7),
 "L1": c7 & (r3 == 10) & gr & (r2 < 10), "L2": c7 & (r3 == 10) & gr & (r2 == 10) & (r1 < 10),
 "S": c7 & (r3 == 10) & gr & (r2 == 10) & (r1 == 10) & (r0 == 10),
 "S need": c7 & (r3 == 10) & gr & (r2 == 10) & (r1 == 10) & (r0 == 10) & ((d["e_dx"] <= 3) | (d["wall_dx"] <= 1) | (d["pit_dx"] <= 1)),
 "R9": c7 & (r3 == 9) & (r2 == 10), "R8": c7 & (r3 == 8) & (r2 > 8), "R7": c7 & (r3 == 7) & (r2 > 7), "R<=6": c7 & (r3 <= 6) & (r2 > r3),
 "R+pit": c7 & (r2 > r3) & pit, "elev stand": c7 & gr & (r3 < 10) & (r2 == r3) & (r1 == r3),
 "o-fall": ok & (mc != 7) & (r2 < r3), "o-rise": ok & (mc != 7) & (r2 > r3), "o-gnd": ok & (mc != 7) & gr & (r2 == r3) & (r1 == r3),
}
def f(ch, R, C): return c3[:, ch, R, C]
FA = f(11, 5, 3) + f(42, 5, 4) + f(47, 5, 3) + f(12, 4, 3)
FB = f(8, 3, 3) + f(20, 3, 4) + f(61, 3, 3)
FC = f(63, 3, 4); LA = f(44, 6, 4)
RISE = {503: 0.9, 113: 0.9, 277: 0.9, 254: 0.6, 289: 0.6, 402: 0.45, 318: 0.45, 469: 0.225, 95: 0.225, 158: 0.225}
bonus = np.zeros(len(H), np.float32)
for u, k in RISE.items():
    bonus += k * H[:, u]
def sim(rise, pre, theta, gain):
    q = Qb.copy()
    if rise:
        q[:, [2, 4]] += bonus[:, None]
    if pre is not None:
        q[:, J] -= (gain * np.maximum(pre - theta, 0))[:, None]
    return np.isin(q.argmax(1), J)
designs = {
 "base": (False, None, 0, 0), "step1 (rise)": (True, None, 0, 0),
 "rise + (FA+FC+LA) th1 g4": (True, FA + FC + LA, 1.0, 4.0),
 "rise + (FA+FC+LA) th1 g8": (True, FA + FC + LA, 1.0, 8.0),
 "rise + ALL th1.5 g4": (True, FA + FB + FC + LA, 1.5, 4.0),
 "rise + ALL th1.5 g8": (True, FA + FB + FC + LA, 1.5, 8.0),
 "base + ALL th1.5 g8": (False, FA + FB + FC + LA, 1.5, 8.0),
 "base + (FA+FC+LA) th1 g8": (False, FA + FC + LA, 1.0, 8.0),
}
print(f"{'P(A)':28s} " + " ".join(f"{c:>7s}" for c in cls))
print(f"{'n':28s} " + " ".join(f"{int(m.sum()):7d}" for m in cls.values()))
for name, args in designs.items():
    a = sim(*args)
    print(f"{name:28s} " + " ".join(f"{a[m].mean():7.2f}" for m in cls.values()))
