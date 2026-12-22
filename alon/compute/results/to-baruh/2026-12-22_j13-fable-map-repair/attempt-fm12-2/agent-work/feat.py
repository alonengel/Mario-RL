"""Per-decision state labels computed from the trace pictures (understanding only)."""
import numpy as np

from lib import load

A_ACTS = np.array([2, 4, 5, 7, 9])


def labels(t):
    pic, ep = t["picture"], t["episode"]
    n = len(pic)
    row = np.full(n, -1)
    col = np.full(n, -1)
    for i in range(n):
        rc = np.argwhere(pic[i] == 3)
        if len(rc):
            row[i], col[i] = rc[-1]
    prev = np.arange(n) - 1
    same = (prev >= 0) & (ep[np.maximum(prev, 0)] == ep)
    prow = np.where(same, row[np.maximum(prev, 0)], -1)
    ok = (row >= 0) & (prow >= 0)
    drow = np.where(ok, row - prow, 0)
    below = np.zeros(n, bool)  # solid directly below Mario
    for i in range(n):
        if row[i] >= 0 and row[i] + 1 < 13:
            below[i] = pic[i][row[i] + 1, col[i]] == 1
    # distance to the nearest enemy to the right in Mario's row or the row below/above
    edist = np.full(n, 99)
    for i in range(n):
        if row[i] < 0:
            continue
        r0, r1 = max(row[i] - 1, 0), min(row[i] + 2, 13)
        cols = np.argwhere(pic[i][r0:r1] == 2)[:, 1]
        cols = cols[cols > col[i]]
        if len(cols):
            edist[i] = cols.min() - col[i]
    return dict(row=row, col=col, drow=drow, below=below, ok=ok, edist=edist)


if __name__ == "__main__":
    import sys
    np.set_printoptions(linewidth=220, precision=3, suppress=True)
    res, t = load(sys.argv[1] if len(sys.argv) > 1 else 0)
    L = labels(t)
    a, rnd = t["action"], t["random"]
    isA = np.isin(a, A_ACTS)
    pol = ~rnd & L["ok"]
    for name, m in (("ground (solid below, same row)", L["below"] & (L["drow"] == 0)),
                    ("rising (row up)", L["drow"] < 0),
                    ("falling, still in air", (L["drow"] > 0) & ~L["below"]),
                    ("falling, now solid below", (L["drow"] > 0) & L["below"]),
                    ("air, same row", ~L["below"] & (L["drow"] == 0))):
        mm = m & pol
        print(f"{name:32s} n={mm.sum():5d}  A-action chosen {isA[mm].mean():.2f}   actions {np.bincount(a[mm], minlength=12)}")
    print("Mario col histogram", np.bincount(L["col"][L["col"] >= 0], minlength=16))
    print("Mario row histogram", np.bincount(L["row"][L["row"] >= 0], minlength=13))
