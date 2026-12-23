"""Find Mario's feet row / centre col in recorded 84x84 pictures (analysis only): template matching + continuity."""
import sys, numpy as np
sys.path.insert(0, "work")
from util import *

SKY = 137
_T = None


def templates():
    global _T
    if _T is None:
        t = load_trace(0)
        m = np.flatnonzero(t["episode"] == 20)
        p = t["picture"][m].astype(np.float32)
        spec = [(4, 49, 56, 3, 10), (7, 45, 51, 9, 16), (16, 67, 72, 30, 35), (17, 67, 72, 30, 37),
                (18, 67, 72, 33, 38), (19, 67, 72, 34, 39)]
        _T = [p[i][r0:r1, c0:c1].copy() for i, r0, r1, c0, c1 in spec]
    return _T


def match_map(pic, T):
    h, w = T.shape
    mask = np.abs(T - SKY) > 4
    win = np.lib.stride_tricks.sliding_window_view(pic, (h, w))
    return (np.abs(win - T) * mask).sum((2, 3)) / mask.sum()


def locate(pics, episode, maxcol=72):
    """feet row, centre col, score per picture; search near the previous position inside an episode"""
    Ts = templates()
    out = np.zeros((len(pics), 3), np.float32)
    prev = None
    for i, pic in enumerate(pics.astype(np.float32)):
        if i == 0 or episode[i] != episode[i - 1]:
            prev = None
        best = (1e9, 0, 0)
        for T in Ts:
            h, w = T.shape
            mm = match_map(pic[:74, :maxcol], T)
            if prev is not None:  # penalise far-away candidates (Mario moves < 6 rows, < 4 cols per decision)
                rr = np.arange(mm.shape[0])[:, None] + h
                cc = np.arange(mm.shape[1])[None, :] + w / 2
                far = (np.abs(rr - prev[0]) > 9) | (np.abs(cc - prev[1]) > 5)
                mm = mm + 6.0 * far
            r, c = np.unravel_index(mm.argmin(), mm.shape)
            if mm[r, c] < best[0]:
                best = (mm[r, c], r + h, c + w / 2)
        out[i] = (best[1], best[2], best[0])
        prev = (best[1], best[2])
    return out


def labels(t, loc):
    """0 ground/standing, 1 rising, 2 falling, from feet-row changes inside an episode"""
    y = loc[:, 0]
    dy = np.zeros_like(y)
    same = t["episode"][1:] == t["episode"][:-1]
    dy[1:] = np.where(same, y[1:] - y[:-1], 0)
    lab = np.where(dy < -0.5, 1, np.where(dy > 0.5, 2, 0))
    return lab, dy


if __name__ == "__main__":
    call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    t = load_trace(call)
    loc = locate(t["picture"], t["episode"])
    np.save(f"work/loc{call:03d}.npy", loc)
    print("score percentiles", np.percentile(loc[:, 2], [5, 25, 50, 75, 90, 95, 99]))
    lab, dy = labels(t, loc)
    print("labels ground/rising/falling", np.bincount(lab))
    print("feet-row histogram", np.bincount(loc[:, 0].astype(int), minlength=75)[20:75])
