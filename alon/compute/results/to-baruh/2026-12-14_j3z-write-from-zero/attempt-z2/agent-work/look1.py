import numpy as np, sys
t = np.load("log/calls/000/trace.npz")
ep, step, x, act, rnd, pic = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["picture"]
def mario(p):
    ys, xs = np.nonzero(p == 3)
    return (int(ys.max()), int(xs[0]), len(ys)) if len(ys) else (-1, -1, 0)
def enemies(p):
    ys, xs = np.nonzero(p == 2)
    return [(int(a), int(b)) for a, b in zip(ys, xs)]
e = int(sys.argv[1]); lo = int(sys.argv[2]); hi = int(sys.argv[3])
idx = np.flatnonzero(ep == e)
prev = None
for i in idx:
    if not (lo <= step[i] <= hi): continue
    r, c, n = mario(pic[i])
    # column of first wall right of mario in his row, and ground below
    row = pic[i][r] if r >= 0 else None
    wall = next((j - c for j in range(c + 1, 16) if row[j] == 1), None) if r >= 0 else None
    print(f"st {step[i]:4d} x {x[i]:4d} dx {'' if prev is None else x[i]-prev:>3} a {act[i]} {'R' if rnd[i] else ' '} mario r{r} c{c} n{n} wall+{wall} en {enemies(pic[i])}")
    prev = x[i]
