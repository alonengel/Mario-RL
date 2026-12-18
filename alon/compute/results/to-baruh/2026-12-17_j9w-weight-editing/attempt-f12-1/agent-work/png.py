import numpy as np, zlib, struct
def write_png(path, img):
    """img: uint8 (H,W) grayscale or (H,W,3)"""
    img = np.asarray(img, dtype=np.uint8)
    if img.ndim == 2:
        ct = 0; H, W = img.shape; raw = img
    else:
        ct = 2; H, W, _ = img.shape; raw = img.reshape(H, W*3)
    data = b"".join(b"\x00" + raw[i].tobytes() for i in range(H))
    def chunk(tag, d):
        c = struct.pack(">I", len(d)) + tag + d
        return c + struct.pack(">I", zlib.crc32(tag + d) & 0xffffffff)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, ct, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(data, 6)) + chunk(b"IEND", b""))
def sheet(frames, ncol, scale=3, pad=2):
    n = len(frames); nrow = (n + ncol - 1)//ncol
    h, w = frames[0].shape
    H = nrow*(h*scale+pad)+pad; W = ncol*(w*scale+pad)+pad
    out = np.full((H, W), 128, np.uint8)
    for i, f in enumerate(frames):
        r, c = divmod(i, ncol)
        big = np.kron(f, np.ones((scale, scale), np.uint8))
        out[pad+r*(h*scale+pad):pad+r*(h*scale+pad)+h*scale, pad+c*(w*scale+pad):pad+c*(w*scale+pad)+w*scale] = big
    return out
