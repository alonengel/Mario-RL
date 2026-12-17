import numpy as np, zlib, struct
def write_png(path, img):
    """img: (H, W) uint8 grayscale or (H, W, 3) uint8 RGB"""
    img = np.ascontiguousarray(img.astype(np.uint8))
    if img.ndim == 2:
        h, w = img.shape; ct = 0; row = w
    else:
        h, w, _ = img.shape; ct = 2; row = w * 3
    raw = b"".join(b"\x00" + img[i].tobytes() for i in range(h))
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ct, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    open(path, "wb").write(png)

def montage(frames, ncol, scale=2, pad=2, padval=255):
    n = len(frames); nrow = (n + ncol - 1) // ncol
    h, w = frames[0].shape[:2]
    H = nrow * (h * scale + pad) + pad; W = ncol * (w * scale + pad) + pad
    if frames[0].ndim == 2:
        out = np.full((H, W), padval, np.uint8)
    else:
        out = np.full((H, W, 3), padval, np.uint8)
    for i, f in enumerate(frames):
        r, c = divmod(i, ncol)
        y = pad + r * (h * scale + pad); x = pad + c * (w * scale + pad)
        big = np.repeat(np.repeat(f, scale, 0), scale, 1)
        out[y:y + h * scale, x:x + w * scale] = big
    return out
