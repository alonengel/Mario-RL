# Find Mario's sprite in the recorded pictures (analysis only): top row of the sprite, or -1.
import numpy as np, sys
T = np.array([[126,115,127],[134,146,142],[140,156,143],[122,115,115],[102,97,102],[112,118,129]], np.float32) - 137.0
Tn = T / np.linalg.norm(T)
def track(pic, c_lo=14, c_hi=52, r_lo=12, r_hi=74):
    """pic: (N,84,84) uint8 -> rows (top of sprite), cols, score"""
    P = pic.astype(np.float32) - 137.0
    N = len(P)
    best = np.full(N, -1.0, np.float32); br = np.zeros(N, int); bc = np.zeros(N, int)
    for r in range(r_lo, r_hi-5):
        for c in range(c_lo, c_hi-2):
            patch = P[:, r:r+6, c:c+3]
            num = (patch * Tn).sum((1,2))
            den = np.sqrt((patch*patch).sum((1,2))) + 1e-6
            # require the rows just above the sprite to be sky-like (Mario's head is on sky or background, weak constraint)
            s = num / den
            upd = s > best
            best[upd] = s[upd]; br[upd] = r; bc[upd] = c
    return br, bc, best
if __name__ == "__main__":
    call = sys.argv[1]
    t = np.load("log/calls/%s/trace.npz" % call)
    br, bc, sc = track(t["picture"])
    np.savez("work/track_%s.npz" % call, row=br, col=bc, score=sc)
    print("call", call, "score pct", np.percentile(sc, [1, 5, 25, 50, 75, 95]))
    ep, st, x = t["episode"], t["step"], t["x_before"]
    if call == "001":
        m = np.flatnonzero((ep == 14) & (st >= 300) & (st < 326))
        print("ep14 hop: rows", br[m], "cols", bc[m], "score", sc[m].round(2))
    m = np.flatnonzero(ep == 9)[40:100]
    print("ep 9 rows", br[m]); print("     cols", bc[m]); print("     score", (sc[m]*100).astype(int)); print("     act ", t["action"][m]); print("     x   ", x[m])
