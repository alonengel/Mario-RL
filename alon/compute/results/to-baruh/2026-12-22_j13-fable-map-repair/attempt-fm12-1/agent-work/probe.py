"""Constructed example maps -> conv3 features. Used to hand-build detector units (no fitting)."""
import sys; sys.path.insert(0,"work")
from lib import *
w0 = dict(np.load("base.npz"))

def scene(hist, ground=True, extra=None):
    """hist: 4 Mario positions (r,c) or None, oldest first. Ground = solid rows 11,12. extra: list of (r,c,value) in all frames."""
    m = np.zeros((4,13,16), np.uint8)
    if ground: m[:, 11:13, :] = 1
    if extra:
        for (r,c,v) in extra: m[:, r, c] = v
    for k, p in enumerate(hist):
        if p is not None: m[k, p[0], p[1]] = 3
    return m

def F_of(scenes):
    return feats(w0, np.stack(scenes))      # (n,64,7,8)

ROWS = range(1, 11); COLS = range(2, 11)
def build_fall():
    """template for 'Mario is one row lower than in the previous frame', summed over positions"""
    W = np.zeros((64,7,8), np.float64)
    for r in ROWS:
        for c in COLS:
            fall = F_of([scene([(r-1,c)]*3 + [(r,c)])])[0]
            same = F_of([scene([(r,c)]*4)])[0]
            d = (fall - same).astype(np.float64)
            # local: keep only conv3 cells whose 5x5 input field contains Mario's cell or the one above
            mask = np.zeros((7,8), bool)
            for i in range(7):
                for j in range(8):
                    if abs(2*i - r) <= 2 and abs(2*j - c) <= 2: mask[i,j] = True
            d = d * mask[None]
            nrm = (d*d).sum()
            if nrm > 0: W += d / nrm          # response to (fall - same) at this position = 1
    return W
if __name__ == "__main__":
    W = build_fall()
    print("template norm", np.sqrt((W*W).sum()), "nonzero", (W!=0).sum())
    # responses on the probes themselves
    res = {"fall":[], "same":[], "rise":[], "fall2":[], "fallscroll":[]}
    for r in ROWS:
        for c in COLS:
            sc = {"fall": scene([(r-1,c)]*3+[(r,c)]), "same": scene([(r,c)]*4),
                  "fall2": scene([(max(r-3,0),c),(max(r-2,0),c),(r-1,c),(r,c)])}
            if r < 10: sc["rise"] = scene([(r+1,c)]*3+[(r,c)])
            for k, s in sc.items():
                res[k].append(float((F_of([s])[0]*W).sum()))
    for k, v in res.items():
        if v: print(f"{k:6s} n={len(v)} min {min(v):7.2f} q10 {np.quantile(v,.1):7.2f} med {np.median(v):7.2f} q90 {np.quantile(v,.9):7.2f} max {max(v):7.2f}")
    np.save("work/Wfall.npy", W)
