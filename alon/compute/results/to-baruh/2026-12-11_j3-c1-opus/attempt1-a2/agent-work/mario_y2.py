# Mario's feet row from scroll-compensated frame differences, restricted to Mario's columns.
import numpy as np
from mario_y import shift_left

def mario_feet(trace, c_lo=38, c_hi=45, thr=20, r_lo=24, r_hi=73):
    ep = trace["episode"]; x = trace["x_before"]; pics = trace["picture"].astype(np.float32)
    n = len(ep); feet = np.full(n, np.nan); head = np.full(n, np.nan)
    for i in range(1, n):
        if ep[i] != ep[i - 1]:
            continue
        dx = (x[i] - x[i - 1]) * 84 / 256
        res = np.nan_to_num(np.abs(pics[i] - shift_left(pics[i - 1], dx)))[r_lo:r_hi, c_lo:c_hi]
        cur = pics[i][r_lo:r_hi, c_lo:c_hi]
        # sprite-like pixels: changed AND not bright (coins/clouds are bright)
        m = (res > thr) & (cur < 160)
        rows = np.flatnonzero(m.sum(axis=1) >= 2)
        if rows.size:
            # take the lowest group of consecutive rows (Mario's body), allowing gaps of 2
            grp_end = rows[-1]; k = len(rows) - 1
            while k > 0 and rows[k] - rows[k - 1] <= 3:
                k -= 1
            feet[i] = grp_end + r_lo; head[i] = rows[k] + r_lo
    return feet, head

if __name__ == "__main__":
    import sys
    call = sys.argv[1]
    t = dict(np.load(f"log/calls/{call}/trace.npz"))
    feet, head = mario_feet(t)
    np.save(f"work/feet_{call}.npy", feet); np.save(f"work/head_{call}.npy", head)
    if len(sys.argv) > 2:
        e = int(sys.argv[2]); lo, hi = int(sys.argv[3]), int(sys.argv[4])
        q = t["q"]; dq = q[:, 1] - q[:, 0]
        idx = np.flatnonzero((t["episode"] == e) & (t["x_before"] >= lo) & (t["x_before"] <= hi))
        print(" ".join(f"{t['x_before'][i]}:{'R' if t['random'][i] else ''}{t['action'][i]}({dq[i]:+.1f})f{'' if np.isnan(feet[i]) else int(feet[i])}h{'' if np.isnan(head[i]) else int(head[i])}" for i in idx))
