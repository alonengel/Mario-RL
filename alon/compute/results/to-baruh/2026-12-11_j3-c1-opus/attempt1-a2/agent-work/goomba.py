import numpy as np
from mario_y import shift_left
def goomba_col(trace, r_lo=65, r_hi=73, c_lo=46):
    ep = trace["episode"]; x = trace["x_before"]; P = trace["picture"].astype(np.float32)
    n = len(ep); col = np.full(n, np.nan)
    for i in range(1, n):
        if ep[i] != ep[i - 1]: continue
        dx = (x[i] - x[i - 1]) * 84 / 256
        res = np.nan_to_num(np.abs(P[i] - shift_left(P[i - 1], dx)))[r_lo:r_hi, c_lo:82]
        dark = P[i][r_lo:r_hi, c_lo:82] < 105
        m = (res > 25) & dark
        cols = np.flatnonzero(m.sum(axis=0) >= 2)
        if cols.size: col[i] = cols.min() + c_lo
    return col
if __name__ == "__main__":
    for call in ("002", "003", "004"):
        t = dict(np.load(f"log/calls/{call}/trace.npz")); g = goomba_col(t); np.save(f"work/goomba_{call}.npy", g)
        x = t["x_before"]
        print(call, "detections", int(np.isfinite(g).sum()), "of", len(g), " by x-range:", np.histogram(x[np.isfinite(g)], bins=[0,200,400,600,800,1000,1400,1600,2100,3200])[0])
