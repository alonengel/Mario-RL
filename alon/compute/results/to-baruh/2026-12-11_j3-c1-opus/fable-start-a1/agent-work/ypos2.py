"""Mario's row in every recorded picture, by subtracting a background taken from earlier-x frames
(the same world columns seen further right on the screen, where Mario is not). Statistics only.
Saves work/y2_CALL.npy (row of blob centre, nan if none) and work/n2_CALL.npy (blob pixel count)."""
import sys, numpy as np
sys.path.insert(0, "work")
from lib import load_call
SC = 84/256
def mario_rows(t, band=(35, 47), rows=(18, 78), thr=12, seed=0):
    rng = np.random.default_rng(seed)
    x = t["x_before"].astype(int); pic = t["picture"]
    order = np.argsort(x, kind="stable"); xs = x[order]
    y = np.full(len(x), np.nan); cnt = np.zeros(len(x), int)
    b0, b1 = band[0]-1, band[1]+1
    for i in range(len(x)):
        lo = np.searchsorted(xs, x[i]-100, "left"); hi = np.searchsorted(xs, x[i]-46, "right")
        J = order[lo:hi]
        if len(J) == 0: continue
        sh = (x[i]-x[J])*SC
        ok = np.abs(sh-np.round(sh)) < 0.2
        J, sh = J[ok], np.round(sh[ok]).astype(int)
        if len(J) > 60:
            k = rng.choice(len(J), 60, replace=False); J, sh = J[k], sh[k]
        st = [pic[j, rows[0]:rows[1], b0+s:b1+s] for j, s in zip(J, sh) if b1+s <= 84]
        if len(st) < 5: continue
        bg = np.median(np.stack(st).astype(np.int16), axis=0)          # one column wider on each side
        cur = pic[i, rows[0]:rows[1], band[0]:band[1]].astype(np.int16)
        w = band[1]-band[0]
        dif = np.minimum.reduce([np.abs(cur-bg[:, k:k+w]) for k in (0, 1, 2)])   # tolerate 1 px misalignment
        m = dif > thr
        rc = m.sum(1)
        cs = np.convolve(rc, np.ones(7, int), "valid")
        b = int(np.argmax(cs))
        if cs[b] >= 6:
            rr = np.arange(b, b+7); y[i] = rows[0] + (rr*rc[b:b+7]).sum()/rc[b:b+7].sum(); cnt[i] = cs[b]
    return y, cnt
if __name__ == "__main__":
    call = sys.argv[1]
    t = load_call(call)
    y, c = mario_rows(t)
    np.save(f"work/y2_{call}.npy", y); np.save(f"work/n2_{call}.npy", c)
    print("found frac", np.isfinite(y).mean())
    for e in (7, 24, 0, 2):
        idx = np.where((t["episode"] == e) & (t["x_before"] > 900) & (t["x_before"] < 1150))[0]
        print(e, " ".join(f"{t['x_before'][i]}{'J' if t['action'][i] else '.'}{y[i]:.0f}" for i in idx))
