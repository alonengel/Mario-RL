"""Track Mario's sprite in the trace pictures (rough): small non-sky blobs, nearest to the previous position.
python track.py CALLDIR OUT.npz [EP K0 K1]  -> saves row (top), col (left), ok flags for every trace row."""
import sys

import numpy as np

SKY = 137


def blobs(p):
    """Connected components of non-sky pixels in rows 14-72 (4-connectivity). Returns list of (r0,r1,c0,c1,n)."""
    m = np.abs(p.astype(int) - SKY) > 12
    m[:14] = False
    m[73:] = False
    seen = np.zeros_like(m)
    out = []
    H, W = m.shape
    for r in range(14, 73):
        for c in range(W):
            if m[r, c] and not seen[r, c]:
                stack = [(r, c)]
                seen[r, c] = True
                pts = []
                while stack:
                    y, x = stack.pop()
                    pts.append((y, x))
                    for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                        if 0 <= yy < H and 0 <= xx < W and m[yy, xx] and not seen[yy, xx]:
                            seen[yy, xx] = True
                            stack.append((yy, xx))
                ys = [a for a, _ in pts]
                xs = [b for _, b in pts]
                out.append((min(ys), max(ys), min(xs), max(xs), len(pts)))
    return out


def sprite_like(b):
    r0, r1, c0, c1, n = b
    h, w = r1 - r0 + 1, c1 - c0 + 1
    return 3 <= h <= 8 and 3 <= w <= 8 and 6 <= n <= 45


if __name__ == "__main__":
    d, out = sys.argv[1], sys.argv[2]
    t = np.load(f"{d}/trace.npz")
    ep, xb, pic = t["episode"], t["x_before"], t["picture"]
    n = len(ep)
    sel = np.arange(n)
    if len(sys.argv) > 5:
        e, k0, k1 = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
        sel = np.flatnonzero(ep == e)[k0:k1]
    row = np.full(n, -1)
    col = np.full(n, -1)
    prev = None
    for i in sel:
        if i == 0 or ep[i] != ep[i - 1]:
            prev = None
        cands = [b for b in blobs(pic[i]) if sprite_like(b)]
        if not cands:
            prev = None
            continue
        if prev is None:
            # predicted screen column: Mario is usually at screen x 80-112 when running right
            pc = 30 if xb[i] > 120 else xb[i] * 84 / 256
            best = min(cands, key=lambda b: abs(b[2] - pc) + 0.2 * abs(b[0] - 60))
        else:
            dxs = 0  # camera may scroll; Mario's screen column changes little
            best = min(cands, key=lambda b: abs(b[2] - prev[1]) * 1.0 + abs(b[0] - prev[0]) * 0.5)
            if abs(best[2] - prev[1]) > 6 or abs(best[0] - prev[0]) > 10:
                prev = None
                continue
        row[i], col[i] = best[0], best[2]
        prev = (best[0], best[2])
    np.savez(out, row=row, col=col)
    if len(sys.argv) > 5:
        for i in sel:
            print(f"step {t['step'][i]:4d} x {xb[i]:5d} act {t['action'][i]:2d} row {row[i]:3d} col {col[i]:3d}")
