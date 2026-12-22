import sys; sys.path.insert(0,"work")
from lib import *; from probe import *
from lab import labels
t, r_ = load("000"); L = labels(t)
F = np.load("work/F000.npy"); S, valid = stacks(t)
n = len(F)
def mpos(p):
    rc = np.argwhere(p==3)
    return (int(rc[-1][0]), int(rc[-1][1])) if len(rc) else None
new = [mpos(S[i,3]) for i in range(n)]; prev = [mpos(S[i,2]) for i in range(n)]
def template(r, c, kind="fall-same"):
    fall = F_of([scene([(r-1,c)]*3 + [(r,c)])])[0].astype(np.float64)
    same = F_of([scene([(r,c)]*4)])[0].astype(np.float64)
    d = fall - same
    mask = np.zeros((7,8), bool)
    for i in range(7):
        for j in range(8):
            if abs(2*i - r) <= 2 and abs(2*j - c) <= 2: mask[i,j] = True
    d = d*mask[None]
    return d, float((d*fall).sum()), float((d*same).sum())
print("pos | probe z(fall) z(same) | real true-falls: n, min/q10/med | real others at same newest pos (not fall): n, med/q90/max | all other states: q99/q999/max")
Ff = F.reshape(n, -1).astype(np.float64)
for c in (7, 6, 8, 5):
    for r in range(2, 11):
        d, zf, zs = template(r, c)
        z = Ff @ d.reshape(-1)
        tf = np.array([valid[i] and new[i]==(r,c) and prev[i] is not None and prev[i][0] < r for i in range(n)])
        sp = np.array([valid[i] and new[i]==(r,c) and prev[i] is not None and prev[i][0] >= r for i in range(n)])
        ot = ~tf & ~sp
        f = lambda a, qs: " ".join(f"{x:6.1f}" for x in (np.quantile(a, qs) if len(a) else [np.nan]*len(qs)))
        print(f"({r:2d},{c}) | {zf:6.1f} {zs:6.1f} | n={tf.sum():3d} {f(z[tf],[0,.1,.5])} | n={sp.sum():4d} {f(z[sp],[.5,.9,1])} | {f(z[ot],[.99,.999,1])}")
