import zlib, struct
import numpy as np

def save_png(path, img):
    """img: uint8 array (H, W) grayscale or (H, W, 3) RGB."""
    img = np.ascontiguousarray(img.astype(np.uint8))
    if img.ndim == 2:
        h, w = img.shape; ctype = 0; rowbytes = img
    else:
        h, w, _ = img.shape; ctype = 2; rowbytes = img.reshape(h, w * 3)
    raw = b"".join(b"\x00" + rowbytes[i].tobytes() for i in range(h))
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    open(path, "wb").write(png)

def grid(frames, ncol, scale=3, pad=2, labels=None):
    """frames: list of (84,84) uint8 -> one big RGB image"""
    n = len(frames); nrow = (n + ncol - 1) // ncol
    H, W = frames[0].shape
    out = np.full((nrow * (H * scale + pad) + pad, ncol * (W * scale + pad) + pad, 3), 255, np.uint8)
    for i, f in enumerate(frames):
        r, c = divmod(i, ncol)
        big = np.kron(f, np.ones((scale, scale), np.uint8))
        y0, x0 = pad + r * (H * scale + pad), pad + c * (W * scale + pad)
        out[y0:y0 + H * scale, x0:x0 + W * scale] = big[..., None]
    return out
