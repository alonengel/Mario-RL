"""Vectorised Mario locator (analysis only): saves work/y_CALL.npy with (top_row, left_col) per trace row, -1 if not found."""
import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv
H_, W_ = 6, 5
def cand_maps(p):
    p = p.astype(np.int16)
    w = swv(p[:72, :52], (H_, W_))            # (67, 48, 6, 5)
    mx = w.max((2, 3)); mn = w.min((2, 3))
    skin = ((w >= 143) & (w <= 168)).sum((2, 3))
    dark = ((w >= 92) & (w <= 128)).sum((2, 3))
    sky = (w == 137).sum((2, 3))
    ok = (mx <= 172) & (mn >= 88) & (skin >= 1) & (dark >= 4) & (sky <= 18)
    ok[:6] = False
    score = skin * 2 + dark - 0.3 * sky
    return ok, score
def track_all(T):
    res = np.full((T.n, 2), -1, int)
    prev = None
    rr, cc = np.meshgrid(np.arange(67), np.arange(48), indexing="ij")
    for i in range(T.n):
        if i in T.first: prev = None
        ok, score = cand_maps(T.pic[i])
        if not ok.any(): continue
        s = np.where(ok, score, -1e9).astype(float)
        if prev is not None:
            near = (np.abs(cc - prev[1]) <= 5) & (np.abs(rr - prev[0]) <= 14) & ok
            if near.any():
                s = np.where(near, score - 1.5 * (np.abs(cc - prev[1]) + 0.5 * np.abs(rr - prev[0])), -1e9)
            else:
                s = s - 0.5 * np.abs(cc - 34)
        else:
            s = s - 0.5 * np.abs(cc - 34)
        k = s.argmax(); r, c = divmod(k, 48)
        res[i] = (r, c); prev = (r, c)
    return res
if __name__ == "__main__":
    call = int(sys.argv[1])
    T = Trace(call)
    res = track_all(T)
    np.save(f"work/y_{call:03d}.npy", res)
    print("found", (res[:, 0] >= 0).mean(), "ground(r==66)", (res[:, 0] == 66).mean())
