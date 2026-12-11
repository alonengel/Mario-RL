"""Rough koopa locator (analysis only): a narrow (2-6 columns) bright blob (>150) standing on the ground line,
at least 5 rows tall within rows 62-71, right of Mario. Bushes are wider; clouds are higher up."""
import numpy as np

def koopa_col(pic, c0=44):
    p = pic.astype(np.int16)
    bright = p[62:72, :] > 150
    colmask = bright.sum(0) >= 4
    cols = np.flatnonzero(colmask)
    cols = cols[cols >= c0]
    if not cols.size:
        return -1
    runs = np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1)
    for r in runs:
        w = r[-1] - r[0] + 1
        if 2 <= w <= 6:
            lo, hi = max(r[0] - 3, 0), min(r[-1] + 4, 84)
            # neighbours must not be bright (not part of a bush)
            if bright[:, lo:r[0]].sum() + bright[:, r[-1] + 1:hi].sum() <= 2:
                return int(r[0])
    return -1
