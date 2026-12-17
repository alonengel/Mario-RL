"""Minimal PNG writer (grayscale or RGB uint8) without PIL."""
import struct
import zlib

import numpy as np


def write_png(path, img):
    img = np.ascontiguousarray(img, dtype=np.uint8)
    if img.ndim == 2:
        h, w = img.shape
        ctype, rowbytes = 0, img.reshape(h, w)
    else:
        h, w, _ = img.shape
        ctype, rowbytes = 2, img.reshape(h, w * 3)
    raw = b"".join(b"\x00" + rowbytes[r].tobytes() for r in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0)))
        f.write(chunk(b"IDAT", zlib.compress(raw, 6)))
        f.write(chunk(b"IEND", b""))


def grid(frames, ncol, scale=3, pad=2, labels=None):
    """frames: list of (84,84) uint8 -> one big RGB image, frames upscaled by `scale`."""
    n = len(frames)
    nrow = (n + ncol - 1) // ncol
    fh, fw = frames[0].shape
    H, W = fh * scale, fw * scale
    out = np.full((nrow * (H + pad) + pad, ncol * (W + pad) + pad, 3), 255, np.uint8)
    for i, f in enumerate(frames):
        r, c = divmod(i, ncol)
        big = np.kron(f, np.ones((scale, scale), np.uint8))
        y, x = pad + r * (H + pad), pad + c * (W + pad)
        out[y:y + H, x:x + W] = big[..., None]
    return out
