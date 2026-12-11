"""Mario's (row, col) in every recorded picture: subtract the same episode's earlier frames, registered by
brute-force horizontal shift. Statistics on the trace only. Saves work/pos_CALL.npy (N,3): row, col, npix."""
import sys, numpy as np
sys.path.insert(0, "work")
from lib import load_call
R0, R1 = 18, 80
def best_shift(a, b, smin, smax):
    """shift s such that a[:, c] ~ b[:, c+s]"""
    best, bs = None, 1e9
    A = a[R0:72].astype(np.int16); B = b[R0:72].astype(np.int16)
    for s in range(smin, smax+1):
        if s >= 70: break
        e = np.abs(A[:, :84-s]-B[:, s:]).mean()
        if e < bs: bs, best = e, s
    return best
def tol_diff(cur, ref, s):
    """|cur - ref shifted by s| with 1 px tolerance; columns where the reference is missing -> 0"""
    out = np.full(cur.shape, 255, np.int16)
    for k in (s-1, s, s+1):
        sh = np.full(cur.shape, -1000, np.int16)
        if k >= 0: sh[:, :84-k] = ref[:, k:]
        else: sh[:, -k:] = ref[:, :84+k]
        out = np.minimum(out, np.abs(cur-sh))
    return out
def positions(t, thr=14):
    ep, x, pic = t["episode"], t["x_before"].astype(int), t["picture"]
    pos = np.full((len(x), 3), np.nan)
    for e in np.unique(ep):
        idx = np.where(ep == e)[0]
        for n, i in enumerate(idx):
            prev = idx[:n]
            refs = []
            for gap in (36, 62):
                c = prev[x[prev] <= x[i]-gap]
                if len(c): refs.append(c[-1])
            if len(refs) < 2: continue
            cur = pic[i].astype(np.int16)
            m = np.ones((84, 84), bool)
            for j in refs:
                exp = int(round((x[i]-x[j])*84/256))
                s = best_shift(pic[i], pic[j], max(0, exp-8), exp+8)
                d = tol_diff(cur, pic[j].astype(np.int16), s)
                m &= (d > thr) & (d < 900)
            m[:R0] = False; m[R1:] = False; m[:, :30] = False; m[:, 56:] = False
            if m.sum() < 5: continue
            # densest 7x7 window
            ii = np.cumsum(np.cumsum(np.pad(m, ((1, 0), (1, 0))), 0), 1)
            win = ii[7:, 7:]-ii[:-7, 7:]-ii[7:, :-7]+ii[:-7, :-7]
            r, c = np.unravel_index(np.argmax(win), win.shape)
            if win[r, c] < 5: continue
            sub = m[r:r+7, c:c+7]; rr, cc = np.nonzero(sub)
            pos[i] = (r+rr.mean(), c+cc.mean(), win[r, c])
    return pos
if __name__ == "__main__":
    call = sys.argv[1]
    t = load_call(call)
    pos = positions(t)
    np.save(f"work/pos_{call}.npy", pos)
    print("found frac", np.isfinite(pos[:, 0]).mean())
    for e in (7, 24, 0, 3):
        idx = np.where((t["episode"] == e) & (t["x_before"] > 940) & (t["x_before"] < 1150))[0]
        print(e, " ".join(f"{t['x_before'][i]}{'J' if t['action'][i] else '.'}{pos[i,0]:.0f},{pos[i,1]:.0f}" for i in idx))
