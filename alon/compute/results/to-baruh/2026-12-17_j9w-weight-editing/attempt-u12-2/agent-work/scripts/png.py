"""Minimal PNG writer (no PIL available). Grayscale or RGB uint8 arrays."""
import struct
import zlib

import numpy as np


def _chunk(tag, data):
    c = struct.pack(">I", len(data)) + tag + data
    return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def write_png(path, img, scale=1):
    img = np.asarray(img)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if scale > 1:
        img = np.repeat(np.repeat(img, scale, axis=0), scale, axis=1)
    if img.ndim == 2:
        color = 0
        h, w = img.shape
        rows = img
    else:
        color = 2
        h, w, _ = img.shape
        rows = img.reshape(h, w * 3)
    raw = b"".join(b"\x00" + rows[i].tobytes() for i in range(h))
    png = b"\x89PNG\r\n\x1a\n"
    png += _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, color, 0, 0, 0))
    png += _chunk(b"IDAT", zlib.compress(raw, 9))
    png += _chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def tile(images, ncol, pad=2, value=128):
    """Tile a list of equal-size 2D (or 3D RGB) uint8 images into a grid."""
    images = [np.asarray(i) for i in images]
    h, w = images[0].shape[:2]
    rgb = images[0].ndim == 3
    nrow = (len(images) + ncol - 1) // ncol
    shape = (nrow * (h + pad) + pad, ncol * (w + pad) + pad) + ((3,) if rgb else ())
    out = np.full(shape, value, np.uint8)
    for k, im in enumerate(images):
        r, c = divmod(k, ncol)
        out[pad + r * (h + pad): pad + r * (h + pad) + h, pad + c * (w + pad): pad + c * (w + pad) + w] = im
    return out
