"""Cell decomposition of a unit's pre-activation (sum over the 64 channels of each 7x7 grid cell of W7[u] * features) at
chosen rows. Prints the 7x7 map of contributions per row (grid row 0 = top; each cell covers ~12 picture rows/cols with
overlap) and the bias.
Usage: python work/analysis/koopa/ko13_cells.py U CALL:EP:STEP [CALL:EP:STEP ...] > work/analysis/koopa/out_ko13_uU.txt
"""
import sys
import numpy as np
from kolib import load, features, obs_for, step4, valid_rows

u = int(sys.argv[1])
w = step4()
W = w["7.weight"][u].astype(np.float64).reshape(64, 7, 7)
b = float(w["7.bias"][u])
loaded = {}
for spec in sys.argv[2:]:
    c, e, s = map(int, spec.split(":"))
    if c not in loaded:
        loaded[c] = load(c)
    res, tr, z = loaded[c]
    i = int(np.flatnonzero((tr["episode"] == e) & (tr["step"] == s))[0])
    f = features(w, obs_for(tr, np.array([i])))[0].astype(np.float64).reshape(64, 7, 7)
    cell = (W * f).sum(0)
    print(f"=== unit {u} c{c} e{e} s{s} x {tr['x_before'][i]} col {z['mario_col_pred'][i]:.1f} feet {z['mario_row_bottom'][i]}: "
          f"pre {cell.sum() + b:+.2f} (bias {b:+.2f})")
    for r in range(7):
        print("   " + " ".join(f"{cell[r, k]:+6.1f}" for k in range(7)))
