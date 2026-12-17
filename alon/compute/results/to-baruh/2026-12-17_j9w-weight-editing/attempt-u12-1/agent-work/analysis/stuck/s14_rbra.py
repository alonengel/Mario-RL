"""Distribution of Q[RB]-Q[RA] (and of the best-right minus best-other) per situation, and its decision-to-decision variation.
Usage: python work/analysis/stuck/s14_rbra.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from slib import load, SITS  # noqa: E402

D = load(0)
Q, lab, ep, st, H = D["Q"], D["lab"], D["ep"], D["st"], D["H"]
d = Q[:, 3] - Q[:, 2]
others = [0, 5, 6, 7, 8, 9, 10, 11]
best_other = Q[:, others].max(1)
right_def = best_other - np.maximum(Q[:, 2], Q[:, 3])  # how far the best of RA/RB is below the best non-right action
print(f"{'sit':12s} {'n':>5s} | RB-RA: mean   p10    p50    p90  | step-to-step |diff| median (same ep, consecutive) | deficit of max(RA,RB) vs best other: p50 p90 p99 | per-unit: RB-RA vs h367 slope")
for s in SITS:
    m = lab == s
    if not m.any():
        continue
    idx = np.flatnonzero(m)
    cons = [i for i in idx[1:] if m[i - 1] and ep[i - 1] == ep[i] and st[i - 1] == st[i] - 1]
    sd = np.median(np.abs(d[cons] - d[np.array(cons) - 1])) if cons else np.nan
    x = H[m, 367]
    slope = np.polyfit(x, d[m], 1)[0] if x.std() > 0.1 else np.nan  # descriptive only
    print(f"{s:12s} {m.sum():5d} | {d[m].mean():6.2f} {np.percentile(d[m],10):6.2f} {np.percentile(d[m],50):6.2f} {np.percentile(d[m],90):6.2f} | {sd:6.3f} | "
          f"{np.percentile(right_def[m],50):6.2f} {np.percentile(right_def[m],90):6.2f} {np.percentile(right_def[m],99):6.2f} | {slope:6.3f}")
