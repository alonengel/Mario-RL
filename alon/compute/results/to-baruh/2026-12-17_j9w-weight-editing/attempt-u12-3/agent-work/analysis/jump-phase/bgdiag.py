"""Diagnostic: picture | panorama background | |difference| for a few frames, Mario band marked.
python bgdiag.py OUT.png EP:POS [EP:POS ...]"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import load_trace  # noqa: E402
from png import montage, save_png, upscale  # noqa: E402

OUT = Path(__file__).resolve().parent
PX = 256 / 84.0
t, _ = load_trace(0)
z = np.load(OUT / "pano.npz")
pano, S, m = z["pano"], z["S"], z["m"]
ep = t["episode"]
tiles = []
for arg in sys.argv[2:]:
    e, p = map(int, arg.split(":"))
    i = np.flatnonzero(ep == e)[p]
    c = np.arange(84)
    X = np.clip(np.rint(S[i] + (c + 0.5) * PX - 0.5).astype(int), 0, pano.shape[1] - 1)
    bg = pano[:, X].copy()
    bg[:12] = t["picture"][i, :12]
    bg = np.nan_to_num(bg, nan=0)
    pic = t["picture"][i].astype(np.float32)
    d = np.clip(np.abs(pic - bg) * 4, 0, 255)
    rgb = []
    for im in (pic, bg, d):
        a = np.stack([im] * 3, -1).astype(np.uint8)
        lo, hi = int(np.floor(m[i] / PX)), int(np.ceil((m[i] + 16) / PX))
        a[83, max(lo, 0):min(hi, 84)] = (255, 0, 0)
        a[0, max(lo, 0):min(hi, 84)] = (255, 0, 0)
        rgb.append(upscale(a, 4))
    tiles += rgb
    print(arg, "row", i, "x", t["x_before"][i], "S", S[i], "m", m[i], "band cols", m[i] / PX, (m[i] + 16) / PX)
save_png(OUT / sys.argv[1], montage(tiles, cols=3))
