"""Zoomed crops around Mario: python crop.py CALL EP FROM TO OUTNAME [--ncol N]
Writes work/agents2/pipe3-units/img/OUTNAME.png. Each tile: picture rows 26..83, cols mcol-14..mcol+26 (scaled x4).
The tracked head row is marked by a dark tick at the left border; columns outside the picture are grey."""
import argparse
import struct
import zlib

import numpy as np

from common import ME, SHORT, load_call


def _chunk(tag, data):
    c = struct.pack(">I", len(data)) + tag + data
    return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def write_png(path, img, scale=1):
    img = np.clip(np.asarray(img), 0, 255).astype(np.uint8)
    if scale > 1:
        img = np.repeat(np.repeat(img, scale, axis=0), scale, axis=1)
    h, w = img.shape
    raw = b"".join(b"\x00" + img[i].tobytes() for i in range(h))
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
    png += _chunk(b"IDAT", zlib.compress(raw, 9)) + _chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


p = argparse.ArgumentParser()
p.add_argument("call", type=int)
p.add_argument("ep", type=int)
p.add_argument("start", type=int)
p.add_argument("end", type=int)
p.add_argument("out")
p.add_argument("--ncol", type=int, default=8)
a = p.parse_args()
d = load_call(a.call, feat=False)
tr = np.load(ME / f"track{a.call:03d}.npz")
ep, st, x, act, rnd, pic = d["episode"], d["step"], d["x_before"], d["action"], d["random"], d["picture"]
m = np.flatnonzero((ep == a.ep) & (st >= a.start) & (st <= a.end))
tiles = []
for i in m:
    mc = int(round(tr["mcol"][i]))
    t = np.full((58, 41), 90, np.uint8)
    for k, cc in enumerate(range(mc - 14, mc + 27)):
        if 0 <= cc < 84:
            t[:, k] = pic[i][26:84, cc]
    hd = tr["head"][i]
    if np.isfinite(hd):
        r = int(hd) - 26
        if 0 <= r < 58:
            t[r, 0:2] = 0
    t[:, 14] = np.minimum(t[:, 14], 200)  # faint guide at the predicted left column
    tiles.append(t)
    print(f"step {st[i]} x {x[i]} h {tr['height'][i]:.0f} act {SHORT[act[i]]}{'*' if rnd[i] else ''}")
ncol = a.ncol
nrow = (len(tiles) + ncol - 1) // ncol
H, W = 58, 41
out = np.full((nrow * (H + 2) + 2, ncol * (W + 2) + 2), 255, np.uint8)
for k, t in enumerate(tiles):
    r, c = divmod(k, ncol)
    out[2 + r * (H + 2): 2 + r * (H + 2) + H, 2 + c * (W + 2): 2 + c * (W + 2) + W] = t
(ME / "img").mkdir(exist_ok=True)
write_png(ME / "img" / f"{a.out}.png", out, scale=4)
print("wrote", ME / "img" / f"{a.out}.png")
