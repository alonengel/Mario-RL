import numpy as np, sys
sys.path.insert(0, "work")
from common import *
def pipe_left(p, row=62):
    """leftmost column of a tall pipe body: value ~116-120 followed by bright 180+ to the right, at given row."""
    p = p.astype(int)
    for c in range(1, 80):
        if 105 <= p[row, c] <= 125 and p[row, c + 1] >= 175 and p[row, c - 1] in range(125, 150):
            return c
    return None
def mario_rows(p, c0, c1):
    p = p.astype(int)
    band = p[14:71, c0:c1]
    rows = np.flatnonzero((np.abs(band - 137) > 8).any(1))
    if len(rows) == 0: return None
    return int(rows.min() + 14), int(rows.max() + 14)
if __name__ == "__main__":
    call, e, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    t, r = load_trace(call)
    for i in np.flatnonzero((t["episode"] == e) & (t["step"] >= lo) & (t["step"] <= hi)):
        p = t["picture"][i]; pl = pipe_left(p)
        mr = mario_rows(p, pl - 7, pl) if pl else None
        print(t["step"][i], t["x_before"][i], NAMES[t["action"][i]] + ("*" if t["random"][i] else ""), f"Q={t['q'][i].max():.1f}", "pipe_left", pl, "mario rows", mr)
