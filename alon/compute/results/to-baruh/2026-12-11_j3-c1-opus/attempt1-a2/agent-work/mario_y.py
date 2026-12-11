# Estimate Mario's vertical position (picture row of his top) from consecutive pictures.
# The camera follows Mario, so the background shifts left by dx*84/256 picture px per decision
# while Mario stays at about the same column. Residual after shift compensation = moving sprites.
import numpy as np

def shift_left(p, s):
    # shift picture p left by s (float) pixels using linear interpolation along columns
    cols = np.arange(84) + s
    c0 = np.floor(cols).astype(int); f = cols - c0
    c0c = np.clip(c0, 0, 83); c1c = np.clip(c0 + 1, 0, 83)
    out = p[:, c0c] * (1 - f) + p[:, c1c] * f
    out[:, c0 + 1 > 83] = np.nan
    return out

def mario_rows(trace, c_lo=36, c_hi=46, thr=18):
    ep = trace["episode"]; x = trace["x_before"]; pics = trace["picture"].astype(np.float32)
    n = len(ep)
    top = np.full(n, np.nan); bot = np.full(n, np.nan)
    for i in range(1, n):
        if ep[i] != ep[i - 1]:
            continue
        dx = (x[i] - x[i - 1]) * 84 / 256
        prev = shift_left(pics[i - 1], dx)
        res = np.abs(pics[i] - prev)[16:80, c_lo:c_hi]
        res = np.nan_to_num(res)
        rows = np.flatnonzero((res > thr).sum(axis=1) >= 2) + 16
        if rows.size:
            top[i] = rows.min(); bot[i] = rows.max()
    return top, bot

if __name__ == "__main__":
    import sys
    t = dict(np.load(f"log/calls/{sys.argv[1]}/trace.npz"))
    top, bot = mario_rows(t)
    e = int(sys.argv[2])
    idx = np.flatnonzero(t["episode"] == e)
    q = t["q"]; dq = q[:, 1] - q[:, 0]
    for i in idx[-int(sys.argv[3]):]:
        print(t["step"][i], t["x_before"][i], ("R" if t["random"][i] else "") + str(t["action"][i]), f"{dq[i]:+.2f}", top[i], bot[i])
