"""Minimal PNG writer (grayscale or RGB uint8) using zlib only."""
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
        ctype, rows = 0, img
    else:
        h, w, _ = img.shape
        ctype, rows = 2, img.reshape(h, w * 3)
    raw = b"".join(b"\x00" + rows[i].tobytes() for i in range(h))
    data = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0))
    data += _chunk(b"IDAT", zlib.compress(raw, 6)) + _chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(data)


def grid(frames, ncol, scale=3, pad=2, padval=128):
    """frames: list of 2D uint8 arrays (same size) -> one big 2D image."""
    frames = [np.kron(f, np.ones((scale, scale), dtype=np.uint8)) for f in frames]
    h, w = frames[0].shape
    nrow = (len(frames) + ncol - 1) // ncol
    out = np.full((nrow * (h + pad) + pad, ncol * (w + pad) + pad), padval, dtype=np.uint8)
    for i, f in enumerate(frames):
        r, c = divmod(i, ncol)
        out[pad + r * (h + pad): pad + r * (h + pad) + h, pad + c * (w + pad): pad + c * (w + pad) + w] = f
    return out
