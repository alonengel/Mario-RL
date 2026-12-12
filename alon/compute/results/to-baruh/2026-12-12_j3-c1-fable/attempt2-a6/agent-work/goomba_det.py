import numpy as np
def goomba_cols(p):
    """centre columns of ground-level goombas in an 84x84 picture"""
    p = p.astype(np.int32)
    m = (p[71] >= 170) & (p[71] <= 205) & (p[69] <= 105) & (p[70] >= 118) & (p[70] <= 150) & (p[68] >= 105) & (p[68] <= 125)
    c = np.flatnonzero(m)
    out = []
    for v in c:
        if not out or v - out[-1] > 2: out.append(int(v))
    return out
if __name__ == "__main__":
    t = np.load("log/calls/000/trace.npz")
    P = t["picture"]; x = t["x_before"]; ep = t["episode"]
    n = np.array([len(goomba_cols(p)) for p in P])
    print("frames with 0/1/2/3+ goombas:", [(n == k).sum() for k in (0, 1, 2)], (n >= 3).sum())
    hist = {}
    for i in np.flatnonzero(n > 0):
        hist[int(x[i] // 100 * 100)] = hist.get(int(x[i] // 100 * 100), 0) + 1
    print("x-hist of frames with goombas:", dict(sorted(hist.items())))
    for e in (26, 13, 21):
        m = np.flatnonzero(ep == e)
        print("ep", e, " ".join(f"{x[i]}:{goomba_cols(P[i])}" for i in m if goomba_cols(P[i]))[:1500])
