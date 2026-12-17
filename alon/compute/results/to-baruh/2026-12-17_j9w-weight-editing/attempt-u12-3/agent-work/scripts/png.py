"""Minimal PNG writer (no PIL available). Grayscale or RGB uint8 arrays."""
import struct
import zlib

import numpy as np


def _chunk(tag, data):
    c = struct.pack(">I", len(data)) + tag + data
    return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def save_png(path, img):
    img = np.asarray(img)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        h, w = img.shape
        color = 0
        rows = img
    else:
        h, w, _ = img.shape
        color = 2
        rows = img.reshape(h, w * 3)
    raw = b"".join(b"\x00" + rows[i].tobytes() for i in range(h))
    data = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, color, 0, 0, 0))
    data += _chunk(b"IDAT", zlib.compress(raw, 9)) + _chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(data)


def upscale(img, k):
    return np.repeat(np.repeat(img, k, axis=0), k, axis=1)


def montage(imgs, cols, pad=2, fill=128):
    """imgs: list of HxW (or HxWx3) uint8 arrays of the same shape."""
    imgs = [np.asarray(i) for i in imgs]
    h, w = imgs[0].shape[:2]
    rgb = imgs[0].ndim == 3
    rows = (len(imgs) + cols - 1) // cols
    shape = (rows * (h + pad) + pad, cols * (w + pad) + pad) + ((3,) if rgb else ())
    out = np.full(shape, fill, np.uint8)
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        out[pad + r * (h + pad): pad + r * (h + pad) + h, pad + c * (w + pad): pad + c * (w + pad) + w] = im
    return out
