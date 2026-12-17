"""Random sample of frames (normal states, x<1000) with detection overlay to estimate tracker error rate."""
import sys
import numpy as np
from common import *
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from png import tile, write_png

t = load_trace()
pic, ep, st, x, act, q = t["picture"], t["episode"], t["step"], t["x_before"], t["action"], t["q"]
tr = np.load(ROOT / "work" / "agents" / "action-prior" / "mario_track.npz")
cam, top, bot, sup = tr["cam"], tr["top"], tr["bot"], tr["support"]
seed = int(sys.argv[1])
rng = np.random.default_rng(seed)
cand = np.flatnonzero((q.max(1) > 5))
m = np.sort(rng.choice(cand, 24, replace=False))
imgs = []
for k, i in enumerate(m):
    p = pic[i]
    rgb = np.stack([p, p, p], -1).copy()
    col = (x[i] - cam[i]) * 84 / 256
    c0 = int(max(0, np.floor(col - 1)))
    c1 = int(min(84, np.ceil(col + 6.5)))
    rgb[82:84, c0:c1] = [255, 0, 0]
    if top[i] >= 0:
        rgb[top[i]:bot[i] + 1, max(c0 - 2, 0)] = [0, 255, 0]
    imgs.append(rgb)
    print(f"#{k:2d} ep {ep[i]} step {st[i]} x {x[i]} rows {top[i]}-{bot[i]} sup {sup[i]}")
write_png(ROOT / "work" / "img" / f"action-prior_rand{seed}.png", tile(imgs, 6), scale=4)
