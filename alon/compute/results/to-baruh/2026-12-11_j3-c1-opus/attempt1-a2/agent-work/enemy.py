# Detect moving sprites on the ground ahead of Mario: scroll-compensated residual in rows 62-73, cols 46-83.
import numpy as np
from mario_y import shift_left
def nearest_enemy(trace, r_lo=60, r_hi=73, c_lo=45, thr=25):
    ep = trace["episode"]; x = trace["x_before"]; P = trace["picture"].astype(np.float32)
    n = len(ep); col = np.full(n, np.nan)
    for i in range(1, n):
        if ep[i] != ep[i - 1]: continue
        dx = (x[i] - x[i - 1]) * 84 / 256
        res = np.nan_to_num(np.abs(P[i] - shift_left(P[i - 1], dx)))[r_lo:r_hi, c_lo:82]
        cnt = (res > thr).sum(axis=0)
        cols = np.flatnonzero(cnt >= 2)
        if cols.size: col[i] = cols.min() + c_lo
    return col
if __name__ == "__main__":
    import sys
    call = sys.argv[1]
    t = dict(np.load(f"log/calls/{call}/trace.npz"))
    col = nearest_enemy(t); np.save(f"work/enemy_{call}.npy", col)
    if len(sys.argv) > 2:
        e = int(sys.argv[2]); lo, hi = int(sys.argv[3]), int(sys.argv[4])
        feet = np.load(f"work/feet_{call}.npy"); q = t["q"]; dq = q[:, 1] - q[:, 0]
        idx = np.flatnonzero((t["episode"] == e) & (t["x_before"] >= lo) & (t["x_before"] <= hi))
        print(" ".join(f"{t['x_before'][i]}:{'R' if t['random'][i] else ''}{t['action'][i]}({dq[i]:+.1f})f{'' if np.isnan(feet[i]) else int(feet[i])}E{'' if np.isnan(col[i]) else int(col[i])}" for i in idx))
