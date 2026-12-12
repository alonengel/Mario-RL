"""python zone.py CALL LO HI  -> features that are on inside x in [LO,HI] and off elsewhere; profile by x"""
import numpy as np, sys
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
t = np.load(f"log/calls/{call}/trace.npz"); zf = np.load(f"work/feats_{call}.npz")
F = zf["f"]; valid = zf["valid"]; x = t["x_before"]
on = valid & (x >= lo) & (x <= hi); off = valid & ((x < lo - 40) | (x > hi + 40))
fon = (F[on] > 0.15).mean(0); foff = (F[off] > 0.15).mean(0); mon = F[on].mean(0)
score = fon - 30 * foff
print("zone", lo, hi, "n on", on.sum(), "n off", off.sum())
top = np.argsort(-score)[:10]
for i in top:
    ch, r, c = i // 49, (i % 49) // 7, i % 7
    prof = []
    for b in range(lo - 42, hi + 43, 7):
        m = valid & (x >= b) & (x < b + 7)
        prof.append(F[m, i].mean() if m.any() else np.nan)
    print(f"  ch{ch:2d} r{r} c{c} (idx {i}): on frac {fon[i]:.2f} mean {mon[i]:.2f} | off frac {foff[i]:.4f} | profile from x={lo-42} step 7: " + " ".join(f"{v:.1f}" for v in prof))
