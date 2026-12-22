"""Check candidate general falling units in the situations where a false alarm would hurt:
standing on a step/pipe with a wall directly ahead (must be able to jump), rising, standing on the ground needing a jump."""
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/pool3.npz"); c3, rows, mc, gr = z["c3"], z["rows"], z["mc"], z["gr"]
Ds = []
for call in (0, 1, 2):
    t, r = load_trace(call); d = describe_all(t)
    s, valid = stacks(t)
    keep = np.flatnonzero(valid & (t["step"] < 400) & (d["mr"] >= 0))
    Ds.append({k: v[keep] for k, v in d.items()})
d = {k: np.concatenate([x[k] for x in Ds]) for k in Ds[0]}
r0, r1, r2, r3 = rows.T
ok = (rows >= 0).all(1); c7 = ok & (mc == 7)
def f(ch, R, C): return c3[:, ch, R, C]
G63 = sum(f(63, R, 4) for R in range(4)); G20 = sum(f(20, R, 4) for R in range(4)); G8 = sum(f(8, R, 3) for R in (2, 3))
FALL7 = f(11, 5, 3) + f(42, 5, 4) + f(47, 5, 3) + f(12, 4, 3) + f(63, 3, 4) + f(44, 6, 4)
cands = {"G63+G20": G63 + G20, "G63+G20+G8(R2,3)": G63 + G20 + G8, "FALL7": FALL7}
st3 = gr & (r2 == r3) & (r1 == r3)
st4 = st3 & (r0 == r3)
cls = {
 "elev stand(4f) wall1": ok & st4 & (r3 < 10) & (d["wall_dx"] == 1),
 "elev stand(4f) no wall": ok & st4 & (r3 < 10) & (d["wall_dx"] > 1),
 "elev stand(3f, r0 differs)": ok & st3 & (r3 < 10) & (r0 != r3),
 "ground stand(4f) need": ok & st4 & (r3 == 10) & ((d["e_dx"] <= 3) | (d["wall_dx"] <= 1) | (d["pit_dx"] <= 1)),
 "ground stand(4f) other": ok & st4 & (r3 == 10) & ~((d["e_dx"] <= 3) | (d["wall_dx"] <= 1) | (d["pit_dx"] <= 1)),
 "rising col7": c7 & (r2 > r3), "rising other col": ok & (mc != 7) & (r2 > r3),
 "falling col7 rows<=8": c7 & (r2 < r3) & (r3 <= 8), "falling col7 row 9": c7 & (r2 < r3) & (r3 == 9), "L1 col7 (row 10)": c7 & (r2 < r3) & (r3 == 10),
 "falling other col": ok & (mc != 7) & (r2 < r3),
 "elev landing now (r2<r3, on solid, row<10) col7": c7 & gr & (r2 < r3) & (r3 < 10),
 "elev landed 1 ago col7": c7 & gr & (r2 == r3) & (r1 < r3) & (r3 < 10),
}
for name, v in cands.items():
    print(f"\n{name}")
    for cn, m in cls.items():
        x = v[m]
        print(f"   {cn:48s} n={len(x):5d} P(>1) {np.mean(x > 1):.2f} P(>1.5) {np.mean(x > 1.5):.2f} P(>2) {np.mean(x > 2):.2f} P(>3) {np.mean(x > 3):.2f} mean {x.mean():.2f}")
