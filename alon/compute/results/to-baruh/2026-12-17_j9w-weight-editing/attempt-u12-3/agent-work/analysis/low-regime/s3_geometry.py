"""Per-row geometry features from the recorded pictures (no game play):

- d1, d3     : mean |pic(i) - pic(i-1)|, |pic(i) - pic(i-3)| over the whole 84x84 picture (static-ness of the input)
- g1, g3     : same but only over the ground rows 74..83 (non-zero only when the screen scrolls)
- s3         : mean |diff| over the play area rows 24..73 excluding the HUD (moving sprites)
- pipe cols  : left picture columns of pipes found in the picture (runs of >= 3 columns bright (>= 170) on rows 63..70)
- SL         : estimated screen-left level x, from the matched pipe (pipe left edges 448, 608, 736, 912)
- mx         : Mario's screen x in NES px = x_before - SL (nan if no pipe matched)
- dpipe      : distance in level px from Mario's x to the blocking x of the next pipe ahead (434, 594, 722, 898)
"""
import numpy as np

from lr_common import HERE, basic

PIPE_LEFT = np.array([448, 608, 736, 912])
BLOCK = PIPE_LEFT - 14
SCALE = 256 / 84

d = basic()
t = d["t"]
pics = t["picture"].astype(np.int16)
n, ep, pos, x = d["n"], d["ep"], d["pos"], d["x"]


def mdiff(a, b, rows=slice(None)):
    return np.abs(a[:, rows].astype(np.int16) - b[:, rows].astype(np.int16)).mean((1, 2))


d1 = np.full(n, np.nan)
d3 = np.full(n, np.nan)
g1 = np.full(n, np.nan)
g3 = np.full(n, np.nan)
s3 = np.full(n, np.nan)
ok1 = pos >= 1
ok3 = pos >= 3
i1 = np.flatnonzero(ok1)
i3 = np.flatnonzero(ok3)
d1[i1] = mdiff(pics[i1], pics[i1 - 1])
d3[i3] = mdiff(pics[i3], pics[i3 - 3])
g1[i1] = mdiff(pics[i1], pics[i1 - 1], slice(74, 84))
g3[i3] = mdiff(pics[i3], pics[i3 - 3], slice(74, 84))
s3[i3] = mdiff(pics[i3], pics[i3 - 3], slice(24, 74))

# pipe detection
bright = (pics[:, 63:71, :] >= 155).all(1)  # (n, 84)
pipe_cols = []
SL = np.full(n, np.nan)
npipes = np.zeros(n, int)
for i in range(n):
    b = bright[i]
    cols = []
    c = 0
    while c < 84:
        if b[c]:
            s = c
            while c < 84 and b[c]:
                c += 1
            if c - s >= 3:
                cols.append(s)
        else:
            c += 1
    npipes[i] = len(cols)
    # candidate SL for each (detected col, pipe) pair; keep pairs with SL in [x-125, x+5]
    best = None
    for col in cols:
        if col == 0:
            continue  # pipe cut by the left screen edge: left edge unknown
        for P in PIPE_LEFT:
            sl = P - (col - 1) * SCALE  # the bright run starts ~1 col right of the outline
            if x[i] - 125 <= sl <= x[i] + 5:
                if best is None or abs((x[i] - sl) - 90) < abs((x[i] - best) - 90):
                    best = sl
    if best is not None:
        SL[i] = best
mx = x - SL

# distance to the next pipe ahead (level px); negative / large values when beyond pipe 4
dpipe = np.full(n, 9999)
for i in range(n):
    ahead = BLOCK[BLOCK >= x[i] - 2]
    if len(ahead):
        dpipe[i] = ahead[0] - x[i]
np.savez(HERE / "geometry.npz", d1=d1, d3=d3, g1=g1, g3=g3, s3=s3, SL=SL, mx=mx, dpipe=dpipe, npipes=npipes)
print("saved geometry.npz")
m = ~np.isnan(mx)
print("rows with SL estimate:", m.sum(), "of", n, "; with x in 400..1000:", np.sum((x >= 400) & (x <= 1000)),
      "of which estimated:", np.sum(m & (x >= 400) & (x <= 1000)))
print("mx percentiles (estimated rows):", np.percentile(mx[m], [0, 1, 5, 25, 50, 75, 95, 99, 100]).round(1))
for e, p_ in ((3, 69), (3, 110), (3, 66), (24, 500), (2, 120)):
    r = np.flatnonzero((ep == e) & (pos == p_))[0]
    print(f"ep {e} pos {p_} x {x[r]} pipes {npipes[r]} SL {SL[r]:.1f} mx {mx[r]:.1f} dpipe {dpipe[r]} d3 {d3[r]:.2f} g3 {g3[r]:.2f}")
