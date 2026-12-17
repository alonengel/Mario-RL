"""Enemy erasure helpers for the late level (static sky map from l05_objects.py)."""
import numpy as np
from latelib import HERE, XJ, R0

SKY = 137.0
_sk = dict(np.load(HERE / "skymap.npz"))
# erasing mask: static sky = at least half of the recorded samples at this (row, level x) are sky-like;
# the non-sky structure is dilated by 1 level px horizontally only (the detector in l05 also dilates 1 row
# vertically, which would keep the lowest row of a Goomba standing on a block).
_share = np.nan_to_num(_sk["share"], nan=0.0)
_nonsky = _share < 0.5
static_sky = ~(_nonsky | np.roll(_nonsky, 1, axis=1) | np.roll(_nonsky, -1, axis=1))


def erase_frame(p, cam, mario_box, keep_rows=None):
    """paint non-Mario objects on static sky with the sky value (component dilated by 1 px).
    keep_rows: optional (r0, r1) picture-row range to restrict erasing to."""
    X = np.clip(np.rint(cam + XJ).astype(int), 0, static_sky.shape[1] - 1)
    ss = static_sky[:, X]
    obj = (np.abs(p.astype(np.float64) - SKY) > 22) & ss
    obj[:R0 + 2] = False
    t, b, c0, c1 = mario_box
    obj[max(t, 0):b, max(c0, 0):c1] = False
    d = obj.copy()
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            d |= np.roll(np.roll(obj, dr, 0), dc, 1)
    d &= ss
    d[max(t, 0):b, max(c0, 0):c1] = False
    if keep_rows is not None:
        d[:keep_rows[0]] = False
        d[keep_rows[1]:] = False
    out = p.copy()
    out[d] = int(SKY)
    return out, int(d.sum())


def box(z, i):
    if z["found"][i]:
        mc = z["mario_col"][i]
        return (z["mario_row_top"][i] - 2, z["mario_row_bottom"][i] + 3, int(np.floor(mc - 3)), int(np.ceil(mc + 3)) + 1)
    mc = z["mario_col_pred"][i]
    return (0, 84, int(np.floor(mc - 3)), int(np.ceil(mc + 3)) + 1)
