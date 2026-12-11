"""Estimate Mario's picture row for every decision of a call (statistics on the trace only).
Saves work/y_CALL.npy : row of Mario's blob centre in the 84x84 picture, nan if not found in the air."""
import sys, numpy as np
sys.path.insert(0, "work")
from lib import load_call
def mario_rows(t, band=(34, 48), rows=(18, 80), thr=10):
    x = t["x_before"].astype(int); pic = t["picture"]
    order = np.argsort(x, kind="stable"); xs = x[order]
    y = np.full(len(x), np.nan); n_s = np.zeros(len(x), int)
    for i in range(len(x)):
        lo = np.searchsorted(xs, x[i]-1, "left"); hi = np.searchsorted(xs, x[i]+1, "right")
        J = order[lo:hi]
        n_s[i] = len(J)
        if len(J) < 4: continue
        sub = pic[J][:, rows[0]:rows[1], band[0]:band[1]].astype(np.int16)
        med = np.median(sub, axis=0)
        d = np.abs(pic[i, rows[0]:rows[1], band[0]:band[1]].astype(np.int16) - med) > thr
        rc = d.sum(1)
        good = np.where(rc >= 2)[0]
        if len(good) >= 2:
            # weight rows by count, keep the densest 8-row window
            best, bs = None, 0
            for r0 in range(0, d.shape[0]-7):
                s = rc[r0:r0+8].sum()
                if s > bs: bs, best = s, r0
            if bs >= 6:
                rr = np.arange(best, best+8); y[i] = rows[0] + (rr*rc[best:best+8]).sum()/rc[best:best+8].sum()
    return y, n_s
if __name__ == "__main__":
    call = sys.argv[1]
    t = load_call(call)
    y, n = mario_rows(t)
    np.save(f"work/y_{call}.npy", y)
    print("found blob frac", np.isfinite(y).mean(), "samples median", np.median(n))
    e = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    idx = np.where(t["episode"] == e)[0][-40:]
    print(" ".join(f"{t['x_before'][i]}:{'J' if t['action'][i] else '.'}:{y[i]:.0f}" for i in idx))
