"""Camera position of every recorded picture of the given calls (joint panorama of all calls), then tracking.
usage: proc.py NEWCALL [OLDCALL ...]   (old calls keep their saved camera positions)"""
import sys, numpy as np
sys.path.insert(0, "work")
from util import *
from track import *

def rule_step(S, a, b):
    v = (b - a) / 4.0; x = float(a)
    for _ in range(4):
        x += v
        if v > 0:
            msx = x - S
            if msx >= 112: S += v
            elif msx >= 80: S += scroll_speed(v)
    return S

def cost_valid(p, P, S):
    b = bg_for(P, S)[11:]
    ok = ~np.isnan(b)
    frac = ok.mean()
    if frac < 0.3: return np.inf, frac
    return float(np.minimum(np.abs(p[11:] - b), 30.0)[ok].mean()), frac

def estimate(t, P, width):
    S = np.zeros(len(t["episode"]))
    for ep in np.unique(t["episode"]):
        m = np.flatnonzero(t["episode"] == ep); xs = t["x_before"][m]
        prev = None
        for k, i in enumerate(m):
            p = t["picture"][i].astype(np.float32)
            if prev is None:
                cands = np.arange(0, max(0.0, xs[0] - 60.0) + 0.26, 0.5); pred = cands[0]
            else:
                dx = max(xs[k] - xs[k - 1], 0)
                pred = rule_step(prev, xs[k - 1], xs[k]) if dx > 0 else prev
                lo, hi = max(prev, pred - 4), min(prev + dx + 1, pred + 4)
                cands = np.arange(lo, max(hi, lo) + 0.01, 0.25)
            costs = [cost_valid(p, P, c)[0] for c in cands]
            if np.isfinite(costs).any():
                prev = float(cands[int(np.argmin(costs))])
            else:
                prev = float(pred)
            S[i] = prev
    return S

def pano_all(ts, Ss, width=3600):
    cat = {k: np.concatenate([t[k] for t in ts]) for k in ("picture", "x_before")}
    cat["episode"] = np.concatenate([t["episode"] + 1000 * j for j, t in enumerate(ts)])
    return build_pano(cat, np.concatenate(Ss), width=width)

if __name__ == "__main__":
    new = int(sys.argv[1]); old = [int(a) for a in sys.argv[2:]]
    ts_old = [load(c) for c in old]; Ss_old = [np.load(f"work/S{c}.npy") for c in old]
    t = load(new)
    P, cnt = pano_all(ts_old, Ss_old)
    for it in range(3):
        S = estimate(t, P, P.shape[1])
        P, cnt = pano_all(ts_old + [t], Ss_old + [S])
        print("iteration", it, "max camera", S.max(), "panorama columns", (cnt > 0).sum(), flush=True)
    np.save(f"work/S{new}.npy", S); np.save("work/P_all.npy", P)
    M, E = track_all(t, P, S)
    np.save(f"work/M{new}.npy", M); np.save(f"work/E{new}.npy", E)
    # picture of the panorama in strips of 1100 world px
    Pd = np.nan_to_num(P, nan=0)
    top = int(np.flatnonzero(cnt > 0).max()) + 1
    strips = [Pd[:, a:a + 1100:2] for a in range(0, top, 1100)]
    wmax = max(s.shape[1] for s in strips)
    img = np.concatenate([np.pad(s, ((0, 4), (0, wmax - s.shape[1]))) for s in strips], 0)
    save_png(f"work/pano_{new}.png", up(img.astype(np.uint8), 2))
    print("done; panorama reaches world x", top)
