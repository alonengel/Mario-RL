"""Goomba detection on every trace row + Mario air detection in x[100,420]; saves s4_det.npz."""
from fg import *  # noqa
from detect import goomba_cols, mario_air

t, res, w = load_all()
N = len(t["episode"])
gnear = np.full(N, -1)   # nearest Goomba foot column at or right of col 30
gall = np.zeros(N, int)  # number of Goombas detected
mtop = np.full(N, -1)
x = t["x_before"]
for i in range(N):
    g = goomba_cols(t["picture"][i])
    gall[i] = len(g)
    gg = [c for c in g if c >= 30]
    gnear[i] = min(gg) if gg else -1
    if 100 <= x[i] <= 420:
        mb = mario_air(t["picture"][i])
        if mb:
            mtop[i] = mb[0]
np.savez(HERE / "s4_det.npz", gnear=gnear, gall=gall, mtop=mtop)
print("rows with a Goomba right of Mario:", int((gnear >= 0).sum()), "of", N)
# where are Goombas detected (x histogram)
xs = x[gnear >= 0]
h, e = np.histogram(xs, bins=np.arange(0, 3300, 100))
print("x-bins with detections:", {int(e[k]): int(h[k]) for k in range(len(h)) if h[k]})
