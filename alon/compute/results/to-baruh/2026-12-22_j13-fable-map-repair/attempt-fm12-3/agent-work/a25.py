"""Coverage of the rising phase by 'rise' hidden units, by Mario row and speed; and what they do in other states."""
import sys
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/c3_base.npz"); rows, keepidx = z["rows"], z["keep"]
L = np.load("work/labels_base.npz"); fall, rise, sg, sa, ok = L["fall"], L["rise"], L["sg"], L["sa"], L["ok"]
t, _ = load_trace(0); w = load_w(); d = describe_all(t)
H = t["hidden"][keepidx]
mr = rows[:, 3]; d32 = rows[:, 3] - rows[:, 2]; d31 = rows[:, 3] - rows[:, 1]; d30 = rows[:, 3] - rows[:, 0]
mc = d["mc"][keepidx]
sets = {
 "S3 (503,113,277)": [503, 113, 277],
 "S5 (+254,289)": [503, 113, 277, 254, 289],
 "S7 (+402,318)": [503, 113, 277, 254, 289, 402, 318],
 "S10 (+469,95,158)": [503, 113, 277, 254, 289, 402, 318, 469, 95, 158],
}
for name, S in sets.items():
    tot = H[:, S].sum(1)
    print(f"\n=== {name}: summed activation; frac > 2 / mean")
    for cn, m in [("rise fast (d32<0)", ok & (d32 < 0)), ("rise slow (d32=0,d31<0)", ok & (d32 == 0) & (d31 < 0)), ("apex/still-air", sa), ("fall (d32>0)", ok & (d32 > 0)), ("fall slow (d32=0,d31>0)", ok & (d32 == 0) & (d31 > 0)), ("still-ground", sg)]:
        print(f"   {cn:26s} n={m.sum():5d} frac>2 {np.mean(tot[m] > 2):.3f} frac>5 {np.mean(tot[m] > 5):.3f} mean {tot[m].mean():6.2f} p10 {np.percentile(tot[m], 10):.2f} p50 {np.percentile(tot[m], 50):.2f} p90 {np.percentile(tot[m], 90):.2f}")
    print("   rise-fast coverage (frac>2) by Mario row 2..9:", [f"{r}:{np.mean(tot[ok & (d32 < 0) & (mr == r)] > 2):.2f}(n{int((ok & (d32 < 0) & (mr == r)).sum())})" for r in range(2, 10)])
    print("   rise-fast coverage (frac>2) by Mario col 4..8:", [f"{c}:{np.mean(tot[ok & (d32 < 0) & (mc == c)] > 2):.2f}(n{int((ok & (d32 < 0) & (mc == c)).sum())})" for c in range(4, 9)])
# per-unit coverage by row for fast rise
print("\nper-unit P(active>0.5) in fast-rise states by Mario row 2..9")
for u in [503, 113, 277, 254, 289, 402, 318, 469, 95, 158, 141, 189, 263, 19, 321, 69, 386]:
    print(f"  unit {u:3d}: " + " ".join(f"{np.mean(H[ok & (d32 < 0) & (mr == r), u] > 0.5):.2f}" for r in range(2, 10)))
