"""Locate small Mario in the 84x84 pictures by template matching (statistics for labelling only)."""
import sys
import numpy as np

SKY = 137


def templates():
    t = np.load("log/calls/000/trace.npz")
    ep, st, pic = t["episode"], t["step"], t["picture"]
    i = np.flatnonzero((ep == 1) & (st == 43))[0]
    tpl = pic[i, 48:57, 36:44].astype(np.float32)   # jump pose, facing right, in front of the sky
    return [tpl]


def find(p, tpl, rows=(5, 75), cols=(10, 74)):
    """best (row, col) of the template top-left, using SAD on pixels that differ from the sky in the template"""
    p = p.astype(np.float32)
    h, w = tpl.shape
    mask = np.abs(tpl - SKY) > 6
    best, arg = 1e9, (0, 0)
    for r in range(rows[0], rows[1] - h):
        for c in range(cols[0], cols[1] - w):
            d = np.abs(p[r:r + h, c:c + w] - tpl)[mask].mean()
            if d < best:
                best, arg = d, (r, c)
    return arg, best


if __name__ == "__main__":
    call, e, s0, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    t = np.load("log/calls/" + call + "/trace.npz")
    ep, st, pic, xb = t["episode"], t["step"], t["picture"], t["x_before"]
    tpl = templates()[0]
    for i in np.flatnonzero((ep == e) & (st >= s0))[:n]:
        (r, c), d = find(pic[i], tpl)
        print("step %d x %d -> mario at row %d col %d  (SAD %.1f)" % (st[i], xb[i], r, c, d))
