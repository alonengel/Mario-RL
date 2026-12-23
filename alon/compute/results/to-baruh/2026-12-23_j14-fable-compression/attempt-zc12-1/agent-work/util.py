"""Helpers for studying recorded traces (analysis only, no weights are chosen here)."""
import struct, zlib
import numpy as np


def save_png(path, img):
    """img: uint8 (H, W) gray or (H, W, 3) rgb."""
    img = np.ascontiguousarray(img, dtype=np.uint8)
    if img.ndim == 2:
        ctype, ch = 0, 1
    else:
        ctype, ch = 2, 3
    h, w = img.shape[:2]
    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def sheet(pics, cols=8, scale=4, pad=2, labels=None):
    """Contact sheet of gray pictures (N, H, W) -> one gray image, each upscaled by `scale`."""
    pics = np.asarray(pics)
    n, h, w = pics.shape
    rows = (n + cols - 1) // cols
    H, W = h * scale + pad, w * scale + pad
    out = np.zeros((rows * H, cols * W), np.uint8)
    for i in range(n):
        r, c = divmod(i, cols)
        out[r * H:r * H + h * scale, c * W:c * W + w * scale] = np.kron(pics[i], np.ones((scale, scale), np.uint8))
    return out


def load_trace(call):
    z = np.load(f"log/calls/{call:03d}/trace.npz")
    return {k: z[k] for k in z.files}
