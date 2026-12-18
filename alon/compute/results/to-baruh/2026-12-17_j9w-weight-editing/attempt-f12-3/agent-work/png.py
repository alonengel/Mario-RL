"""Minimal grayscale PNG writer (no extra packages) and a montage helper."""
import struct
import zlib

import numpy as np


def write_png(path, img):
    img = np.asarray(img, dtype=np.uint8)
    h, w = img.shape
    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def montage(pics, cols=8, scale=3, pad=4):
    """pics: list of 84x84 arrays -> one image, row-major, frames separated by a light border."""
    pics = [np.kron(np.asarray(p, dtype=np.uint8), np.ones((scale, scale), dtype=np.uint8)) for p in pics]
    h, w = pics[0].shape
    rows = (len(pics) + cols - 1) // cols
    out = np.full((rows * (h + pad) + pad, cols * (w + pad) + pad), 128, dtype=np.uint8)
    for i, p in enumerate(pics):
        r, c = divmod(i, cols)
        out[pad + r * (h + pad): pad + r * (h + pad) + h, pad + c * (w + pad): pad + c * (w + pad) + w] = p
    return out
