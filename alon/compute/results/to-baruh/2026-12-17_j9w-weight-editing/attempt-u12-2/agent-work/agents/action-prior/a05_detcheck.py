"""Draw detected Mario rows (green bar left of band, top..bottom row), predicted band (red), support row (blue).
python a05_detcheck.py EP FROM TO EVERY OUTNAME"""
import sys
import numpy as np
from common import *
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from png import tile, write_png

t = load_trace()
pic, ep, st, x, act, rnd, q = t["picture"], t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["q"]
tr = np.load(ROOT / "work" / "agents" / "action-prior" / "mario_track.npz")
cam, top, bot, npix, sup = tr["cam"], tr["top"], tr["bot"], tr["npix"], tr["support"]
e, a, b, every = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
name = sys.argv[5]
m = np.flatnonzero((ep == e) & (st >= a) & (st <= b))[::every]
imgs = []
for i in m:
    p = pic[i]
    rgb = np.stack([p, p, p], -1).copy()
    col = (x[i] - cam[i]) * 84 / 256
    c0 = int(max(0, np.floor(col - 1)))
    c1 = int(min(84, np.ceil(col + 6.5)))
    rgb[82:84, c0:c1] = [255, 0, 0]
    if top[i] >= 0:
        cc = max(c0 - 2, 0)
        rgb[top[i]:bot[i] + 1, cc] = [0, 255, 0]
    rgb[sup[i], min(c1, 83):min(c1 + 2, 84)] = [0, 0, 255]
    imgs.append(rgb)
    print(f"step {st[i]} x {x[i]} col {col:.1f} rows {top[i]}-{bot[i]} n={npix[i]} support={sup[i]} act {NAMES[act[i]]}{'*' if rnd[i] else ''} maxQ {q[i].max():.1f}")
out = ROOT / "work" / "img" / name
write_png(out, tile(imgs, 6), scale=4)
print("wrote", out)
