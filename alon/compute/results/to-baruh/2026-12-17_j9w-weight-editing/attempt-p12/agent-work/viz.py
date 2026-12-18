import numpy as np, zlib, struct, sys
def write_png(path, img):
    img = np.asarray(img, dtype=np.uint8)
    h, w = img.shape
    raw = b"".join(b"\x00" + img[i].tobytes() for i in range(h))
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    open(path, "wb").write(png)

def strip(pics, scale=3, cols=8):
    n = len(pics); rows = (n + cols - 1) // cols
    H = 84 * scale + 4; W = 84 * scale + 4
    out = np.full((rows * H, cols * W), 128, np.uint8)
    for i, p in enumerate(pics):
        r, c = divmod(i, cols)
        big = np.kron(p, np.ones((scale, scale), np.uint8))
        out[r * H + 2:r * H + 2 + 84 * scale, c * W + 2:c * W + 2 + 84 * scale] = big
    return out

if __name__ == "__main__":
    call, e, s0, s1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    stepby = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    t = np.load(f"log/calls/{call}/trace.npz")
    m = (t["episode"] == e) & (t["step"] >= s0) & (t["step"] <= s1)
    idx = np.flatnonzero(m)[::stepby]
    pics = t["picture"][idx]
    print("steps", t["step"][idx], "x", t["x_before"][idx], "a", t["action"][idx])
    write_png(f"work/v_{call}_{e}_{s0}_{s1}.png", strip(pics))
