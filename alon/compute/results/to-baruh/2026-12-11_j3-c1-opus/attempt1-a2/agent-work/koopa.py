# Locate a bright moving sprite (the Koopa) on the ground ahead of Mario: scroll-compensated residual & bright pixels.
import numpy as np
from mario_y import shift_left
def koopa_col(trace, r_lo=61, r_hi=73, c_lo=44):
    ep = trace["episode"]; x = trace["x_before"]; P = trace["picture"].astype(np.float32)
    n = len(ep); col = np.full(n, np.nan)
    for i in range(1, n):
        if ep[i] != ep[i - 1] or x[i] < 1450 or x[i] > 1800: continue
        dx = (x[i] - x[i - 1]) * 84 / 256
        res = np.nan_to_num(np.abs(P[i] - shift_left(P[i - 1], dx)))[r_lo:r_hi, c_lo:82]
        bright = P[i][r_lo:r_hi, c_lo:82] > 165
        m = (res > 25) & bright
        cnt = m.sum(axis=0)
        cols = np.flatnonzero(cnt >= 2)
        if cols.size: col[i] = cols.min() + c_lo
    return col
if __name__ == "__main__":
    import sys
    for call in sys.argv[1].split(","):
        t = dict(np.load(f"log/calls/{call}/trace.npz")); col = koopa_col(t); np.save(f"work/koopa_{call}.npy", col)
        print(call, "detections:", int(np.isfinite(col).sum()))
    t = dict(np.load("log/calls/004/trace.npz")); col = np.load("work/koopa_004.npy")
    for e in (9, 11, 16, 27, 23, 0):
        idx = np.flatnonzero((t["episode"] == e) & (t["x_before"] >= 1580) & (t["x_before"] <= 1700))
        print(e, " ".join(f"{t['x_before'][i]}:K{'' if np.isnan(col[i]) else int(col[i])}" for i in idx))
