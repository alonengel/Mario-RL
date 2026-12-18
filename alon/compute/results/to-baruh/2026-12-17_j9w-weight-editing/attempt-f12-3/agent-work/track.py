"""Track Mario's height during a stretch where the screen does not scroll.
The background is the per-pixel median of the stretch; Mario is what differs from it inside a column band.
track.py CALL EP START COUNT COL0 COL1 [print_from print_count]"""
import sys
import numpy as np
from lib import load_call, episodes, ACT


def mario_rows(pic, col0, col1, thr=10):
    """for a stack of pictures (T,84,84) with a fixed background: (top row, bottom row, n pixels) per frame."""
    bg = np.median(pic, axis=0)
    out = []
    for p in pic:
        d = np.abs(p.astype(float) - bg)[14:73, col0:col1 + 1] > thr
        rows = np.flatnonzero(d.any(1))
        out.append((int(rows.min()) + 14, int(rows.max()) + 14, int(d.sum())) if len(rows) else (-1, -1, 0))
    return np.array(out)


if __name__ == "__main__":
    call, ep, start, count, c0, c1 = (int(v) for v in sys.argv[1:7])
    pf = int(sys.argv[7]) if len(sys.argv) > 7 else start
    pc = int(sys.argv[8]) if len(sys.argv) > 8 else 40
    tr, res = load_call(call)
    sl = dict(episodes(tr))[ep]
    pic = tr["picture"][sl][start:start + count]
    x, a, rnd, q = tr["x_before"][sl], tr["action"][sl], tr["random"][sl], tr["q"][sl].astype(float)
    h = tr["hidden"][sl].astype(float)
    mr = mario_rows(pic, c0, c1)
    for i in range(pf, pf + pc):
        t, b, npx = mr[i - start]
        print(f"{i:4d} x={int(x[i])} {ACT[a[i]]:6s}{'*' if rnd[i] else ' '} top {t:3d} bottom {b:3d} npx {npx:3d}  h349 {h[i,349]:5.1f} h322 {h[i,322]:5.1f} h463 {h[i,463]:5.1f} h335 {h[i,335]:5.1f} h137 {h[i,137]:5.1f} h367 {h[i,367]:5.1f} h432 {h[i,432]:5.1f} h379 {h[i,379]:5.1f} h244 {h[i,244]:5.1f} h129 {h[i,129]:5.1f} n={int((h[i]>0).sum())}")
