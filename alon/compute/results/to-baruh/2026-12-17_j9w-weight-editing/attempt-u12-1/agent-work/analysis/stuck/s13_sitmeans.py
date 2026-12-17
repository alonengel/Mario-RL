"""Mean (and 10th/90th pct) activation of candidate units per situation label (slib labels), plus a few unit differences.
Usage: python work/analysis/stuck/s13_sitmeans.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from slib import load, SITS  # noqa: E402

D = load(0)
H, lab = D["H"], D["lab"]
units = [349, 322, 367, 379, 432, 463, 335, 137, 244, 148, 446]
print(f"{'sit':12s} {'n':>5s} " + " ".join(f"{u:>12d}" for u in units))
for s in SITS:
    m = lab == s
    if not m.any():
        continue
    cells = []
    for u in units:
        h = H[m, u]
        cells.append(f"{h.mean():5.1f}({np.percentile(h,10):4.1f}-{np.percentile(h,90):4.1f})"[:12].rjust(12))
    print(f"{s:12s} {m.sum():5d} " + " ".join(cells))
print("\ncombinations (mean, p10, p90):")
combos = {"349-463": (349, 463), "367-0.5*463": None, "349-335": (349, 335)}
for s in SITS:
    m = lab == s
    if not m.any():
        continue
    a = H[m, 349] - H[m, 463]
    b = H[m, 367] - 0.5 * H[m, 463]
    c = H[m, 349] - H[m, 335]
    print(f"{s:12s} 349-463: {a.mean():6.1f} ({np.percentile(a,10):5.1f},{np.percentile(a,90):5.1f})  "
          f"367-.5*463: {b.mean():6.1f} ({np.percentile(b,10):5.1f},{np.percentile(b,90):5.1f})  "
          f"349-335: {c.mean():6.1f} ({np.percentile(c,10):5.1f},{np.percentile(c,90):5.1f})")
