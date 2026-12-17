"""Rough Mario detector for open-ground stretches where the camera follows Mario (Mario near columns 35-42).
Returns (top_row, bottom_row) of pixels that differ from the sky (137) in the given columns, rows 14..71,
ignoring very bright pixels (clouds, bushes) and the ground."""
import numpy as np


def mario_extent(p, c0=35, c1=43):
    p = p.astype(int)
    band = p[14:72, c0:c1]
    mask = (np.abs(band - 137) > 10) & (band < 175)
    rows = np.flatnonzero(mask.sum(1) >= 2)
    if len(rows) == 0:
        return None
    return int(rows.min() + 14), int(rows.max() + 14)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "work")
    from common import *
    call, e, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    t, r = load_trace(call)
    for i in np.flatnonzero((t["episode"] == e) & (t["x_before"] >= lo) & (t["x_before"] <= hi)):
        print(t["step"][i], t["x_before"][i], NAMES[t["action"][i]] + ("*" if t["random"][i] else ""),
              f"Q={t['q'][i].max():.0f}", mario_extent(t["picture"][i]))
