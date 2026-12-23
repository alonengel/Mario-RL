import numpy as np, zlib, struct

def save_png(path, img):
    """img: uint8 (H, W) grayscale or (H, W, 3) RGB."""
    img = np.ascontiguousarray(img, dtype=np.uint8)
    if img.ndim == 2:
        ctype, h, w = 0, *img.shape
        raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))
    else:
        ctype, (h, w, _) = 2, img.shape
        raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))
    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0)) \
        + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    open(path, "wb").write(png)

def up(img, k=4):
    return np.kron(img, np.ones((k, k), dtype=np.uint8))

def montage(imgs, cols, k=4, pad=2, labels=None):
    """imgs: list of (84,84) uint8. Returns one big image."""
    imgs = [up(i, k) for i in imgs]
    h, w = imgs[0].shape
    rows = (len(imgs) + cols - 1) // cols
    out = np.full((rows * (h + pad), cols * (w + pad)), 128, np.uint8)
    for n, im in enumerate(imgs):
        r, c = divmod(n, cols)
        out[r * (h + pad): r * (h + pad) + h, c * (w + pad): c * (w + pad) + w] = im
    return out

def load(call):
    z = np.load(f"log/calls/{call:03d}/trace.npz")
    return {k: z[k] for k in z.files}
