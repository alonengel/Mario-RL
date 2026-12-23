"""Helpers for studying traces (no game code here)."""
import struct
import zlib

import numpy as np


def save_png(path, img):
    """img: uint8 (H, W) grayscale or (H, W, 3) RGB."""
    img = np.ascontiguousarray(img, dtype=np.uint8)
    if img.ndim == 2:
        color, raw = 0, img
    else:
        color, raw = 2, img.reshape(img.shape[0], -1)
    h, w = img.shape[:2]
    data = b"".join(b"\x00" + raw[r].tobytes() for r in range(h))

    def chunk(tag, payload):
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, color, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(data, 6)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def montage(pics, cols, scale=3, pad=2):
    """pics: (N, H, W) uint8 -> one grayscale image, row-major."""
    n, h, w = pics.shape
    rows = (n + cols - 1) // cols
    out = np.full((rows * (h * scale + pad) + pad, cols * (w * scale + pad) + pad), 0, np.uint8)
    for i in range(n):
        r, c = divmod(i, cols)
        big = np.repeat(np.repeat(pics[i], scale, 0), scale, 1)
        y, x = pad + r * (h * scale + pad), pad + c * (w * scale + pad)
        out[y:y + h * scale, x:x + w * scale] = big
    return out


def load_trace(call):
    z = np.load(f"log/calls/{call:03d}/trace.npz")
    return {k: z[k] for k in z.files}
