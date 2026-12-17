"""Find decisions where Mario stands/walks on top of pipe 3 or pipe 4 (from pictures)."""
import numpy as np, sys
sys.path.insert(0, "work")
from common import *


def lip_cols(p):
    """column range of a tall-pipe lip: row 55 very dark over >= 8 consecutive columns, rows 51-53 partly bright."""
    p = p.astype(int)
    dark = p[55] < 95
    best = None
    c = 0
    while c < 84:
        if dark[c]:
            d = c
            while d < 84 and dark[d]:
                d += 1
            if d - c >= 8 and (p[52, c:d] > 150).sum() >= 4:
                best = (c, d)
            c = d
        else:
            c += 1
    return best


def mario_on_lip(p, lc):
    p = p.astype(int)
    c0, c1 = lc
    band = p[42:50, max(0, c0 - 2):min(84, c1 + 2)]
    return int(((np.abs(band - 137) > 10) & (band < 175)).sum())


if __name__ == "__main__":
    res = []
    for call in ("000", "001", "002"):
        t, r = load_trace(call)
        ep, x, a = t["episode"], t["x_before"], t["action"]
        for i in np.flatnonzero(((x >= 725) & (x <= 770)) | ((x >= 898) & (x <= 946))):
            p = t["picture"][i]
            lc = lip_cols(p)
            if lc is None:
                continue
            n = mario_on_lip(p, lc)
            if n >= 4:
                res.append((call, int(ep[i]), int(t["step"][i]), int(x[i]), NAMES[a[i]], lc, "p3" if x[i] < 800 else "p4", n))
    print(len(res), "candidate states")
    from collections import Counter
    print(Counter(r_[6] for r_ in res))
    for row in res[:60]:
        print(row)
