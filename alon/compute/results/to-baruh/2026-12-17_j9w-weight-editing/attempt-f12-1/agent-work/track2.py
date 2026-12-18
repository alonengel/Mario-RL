# Mario tracker with a column prior; labels: air / ground-running / just-landed. Analysis only.
import numpy as np, sys
T = np.array([[126,115,127],[134,146,142],[140,156,143],[122,115,115],[102,97,102],[112,118,129]], np.float32) - 137.0
Tn = T / np.linalg.norm(T)
def track(pic, x):
    P = pic.astype(np.float32) - 137.0
    N = len(P)
    best = np.full(N, -1.0, np.float32); br = np.zeros(N, int); bc = np.zeros(N, int)
    exp_c = np.clip(np.round(x * 84.0/256.0 - 0.5), 0, 39).astype(int)      # sprite's left column if the screen did not scroll; capped
    for r in range(8, 69):
        for c in range(8, 46):
            ok = (c >= exp_c - 9) & (c <= exp_c + 4)
            patch = P[:, r:r+6, c:c+3]
            s = (patch * Tn).sum((1,2)) / (np.sqrt((patch*patch).sum((1,2))) + 1e-6)
            upd = ok & (s > best)
            best[upd] = s[upd]; br[upd] = r; bc[upd] = c
    return br, bc, best
if __name__ == "__main__":
    for call in sys.argv[1:]:
        t = np.load("log/calls/%s/trace.npz" % call)
        ep, st, x = t["episode"], t["step"], t["x_before"]
        br, bc, sc = track(t["picture"], x)
        N = len(ep)
        good = sc > 0.80
        prev_ok = np.r_[False, (ep[1:]==ep[:-1])]; next_ok = np.r_[(ep[1:]==ep[:-1]), False]
        yp = np.r_[br[0], br[:-1]]; yn = np.r_[br[1:], br[-1]]
        gp = np.r_[False, good[:-1]]; gn = np.r_[good[1:], False]
        valid = good & gp & gn & prev_ok & next_ok
        landed = valid & (yp <= br - 2) & (np.abs(yn - br) <= 1)                 # was higher, now stays
        ground = valid & (np.abs(yp - br) <= 1) & (np.abs(yn - br) <= 1)         # level for 3 frames (standing/running, or the very top of a jump)
        rising = valid & (yp >= br + 2)
        falling = valid & (yp <= br - 2) & (yn >= br + 2)
        np.savez("work/track_%s.npz" % call, row=br, col=bc, score=sc, landed=landed, ground=ground, rising=rising, falling=falling, valid=valid)
        print("call %s: N %d good %d | landed %d ground %d rising %d falling %d | col pct %s" % (call, N, good.sum(), landed.sum(), ground.sum(), rising.sum(), falling.sum(), np.percentile(bc[good],[1,25,50,75,99])))
