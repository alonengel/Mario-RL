import zlib, struct
import numpy as np

def save_png(path, img):
    """img: uint8 (H,W) gray or (H,W,3) RGB"""
    img = np.asarray(img, dtype=np.uint8)
    if img.ndim == 2:
        ctype = 0
        raw = img
    else:
        ctype = 2
        raw = img.reshape(img.shape[0], -1)
    h, w = img.shape[:2]
    data = b"".join(b"\x00" + raw[i].tobytes() for i in range(h))
    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(data, 6)) + chunk(b"IEND", b"")
    open(path, "wb").write(png)

def upscale(img, k):
    return np.repeat(np.repeat(img, k, axis=0), k, axis=1)

def montage(imgs, ncol, k=3, pad=2, labels=None):
    """imgs: list of (H,W) uint8. returns big gray image"""
    imgs = [upscale(np.asarray(i, dtype=np.uint8), k) for i in imgs]
    h, w = imgs[0].shape
    nrow = (len(imgs) + ncol - 1) // ncol
    out = np.full((nrow * (h + pad) + pad, ncol * (w + pad) + pad), 128, dtype=np.uint8)
    for n, im in enumerate(imgs):
        r, c = divmod(n, ncol)
        out[pad + r * (h + pad): pad + r * (h + pad) + h, pad + c * (w + pad): pad + c * (w + pad) + w] = im
    return out
