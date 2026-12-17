"""Check camera model: draw a red tick at the predicted Mario column (top and bottom) on frames.
python a04_camcheck.py EP FROM TO [EVERY] OUTNAME"""
import sys
import numpy as np
from pathlib import Path
from common import *
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from png import tile, write_png
from mario_pos import camera_track

t = load_trace()
pic, ep, st, x, act, rnd = t["picture"], t["episode"], t["step"], t["x_before"], t["action"], t["random"]
cam = camera_track(x, ep)
e, a, b = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
every = int(sys.argv[4]) if len(sys.argv) > 5 else 1
name = sys.argv[-1]
m = np.flatnonzero((ep == e) & (st >= a) & (st <= b))[::every]
imgs = []
for i in m:
    p = pic[i]
    rgb = np.stack([p, p, p], -1).copy()
    col = (x[i] - cam[i]) * 84 / 256
    c0 = int(round(col))
    c1 = int(round(col + 16 * 84 / 256))
    for c in range(max(c0, 0), min(c1, 84)):
        rgb[82:84, c] = [255, 0, 0]
        rgb[13, c] = [255, 0, 0]
    imgs.append(rgb)
    print(f"step {st[i]} x {x[i]} cam {cam[i]:.0f} screen_x {x[i]-cam[i]:.0f} col {col:.1f} act {NAMES[act[i]]}{'*' if rnd[i] else ''} maxQ {t['q'][i].max():.1f}")
out = ROOT / "work" / "img" / name
write_png(out, tile(imgs, 6), scale=4)
print("wrote", out)
