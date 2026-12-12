"""Which conv3 features mark a place?  python work/landmark.py CALL X0 X1 [min_frac_in]
Lists features that are active for (almost) every recorded frame with x in [X0, X1] and rare elsewhere,
with their x-profile (fraction active per 7-px bin around the window)."""
import sys
import numpy as np
call, x0, x1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
minin = float(sys.argv[4]) if len(sys.argv) > 4 else 0.85
t = np.load(f"log/calls/{call}/trace.npz")
Fz = np.load(f"work/feat_{call}.npz")
valid = Fz["valid"]
F = Fz["feat"]
xb = t["x_before"]
inside = valid & (xb >= x0) & (xb <= x1)
outside = valid & ((xb < x0 - 60) | (xb > x1 + 60))
on = F > 0.1
fin = on[inside].mean(0)
fout = on[outside].mean(0)
med = np.median(F[inside].astype(np.float32), axis=0)
cand = np.flatnonzero(fin >= minin)
cand = cand[np.argsort(fout[cand])][:14]
print(f"frames inside {inside.sum()}, outside {outside.sum()}")
bins = list(range(x0 - 42, x1 + 43, 7))
print("feature        in    out   median | frac active per 7-px bin from x=%d" % bins[0])
for k in cand:
    prof = []
    for b in bins:
        m = valid & (xb >= b) & (xb < b + 7)
        prof.append(on[m][:, k].mean() if m.sum() >= 3 else np.nan)
    xs_out = xb[outside & on[:, k]]
    where = np.unique(xs_out // 100 * 100, return_counts=True)
    print(f"ch{k // 49}[{k % 49 // 7},{k % 7}]".ljust(12) + f" {fin[k]:.2f}  {fout[k]:.3f}  {med[k]:.2f}  | " + " ".join("--" if np.isnan(v) else f"{int(round(v * 9))}" for v in prof)
          + "  | elsewhere: " + " ".join(f"{a}:{n}" for a, n in zip(*where)))
