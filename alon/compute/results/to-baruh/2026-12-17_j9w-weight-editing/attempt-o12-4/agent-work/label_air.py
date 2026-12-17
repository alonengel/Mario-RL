"""Label each decision: Mario's row in the newest picture (jump-pose template), and the change since the previous
decision. Saves work/air_<call>.npz with row, sad, dy (row now - row before; >0 = moving down)."""
import sys
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SKY = 137.0


def get_templates():
    t = np.load("log/calls/000/trace.npz")
    ep, st, pic = t["episode"], t["step"], t["picture"]
    i = np.flatnonzero((ep == 1) & (st == 43))[0]
    tpl = pic[i, 48:57, 36:44].astype(np.float32)
    return [tpl, tpl[:, ::-1].copy()]          # facing right, facing left


def match(pics, tpl, r0=3, r1=76, c0=4, c1=80):
    h, w = tpl.shape
    mask = (np.abs(tpl - SKY) > 6).astype(np.float32)
    msum = mask.sum()
    rows, cols, sads = [], [], []
    for p in pics:
        win = sliding_window_view(p[r0:r1, c0:c1].astype(np.float32), (h, w))
        sad = (np.abs(win - tpl) * mask).sum((2, 3)) / msum
        k = np.argmin(sad)
        r, c = divmod(k, sad.shape[1])
        rows.append(r + r0); cols.append(c + c0); sads.append(sad[r, c])
    return np.array(rows), np.array(cols), np.array(sads)


def main(call):
    t = np.load("log/calls/" + call + "/trace.npz")
    ep, st, pic = t["episode"], t["step"], t["picture"]
    best = None
    for tpl in get_templates():
        r, c, s = match(pic, tpl)
        if best is None:
            best = [r, c, s]
        else:
            m = s < best[2]
            best[0][m], best[1][m], best[2][m] = r[m], c[m], s[m]
    row, col, sad = best
    prev = np.r_[-1, np.arange(len(ep) - 1)]
    same = np.r_[False, ep[1:] == ep[:-1]]
    dy = np.where(same, row - row[prev], 0)
    np.savez("work/air_" + call + ".npz", row=row, col=col, sad=sad, dy=dy)
    print(call, "decisions", len(ep), " good matches (SAD<8):", int((sad < 8).sum()))


if __name__ == "__main__":
    for c in sys.argv[1].split(","):
        main(c)
