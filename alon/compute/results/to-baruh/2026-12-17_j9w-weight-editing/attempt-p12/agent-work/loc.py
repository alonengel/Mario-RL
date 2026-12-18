"""Locate Mario in the 84x84 pictures of a trace by template matching (analysis only)."""
import numpy as np
TPL = np.array([[137,125,113,124,152,140],
                [136,137,150,145,137,136],
                [134,138,153,142,137,137],
                [139,120,112,111,128,136],
                [137,102, 97,103,122,136],
                [132,116,121,131,136,137]], float)
def locate(pic, x, maxx, tpls=(TPL,)):
    """pic (84,84) uint8; returns (row_top, col_left, score). Search near the predicted column."""
    sx = min(x, x - maxx + 112) if maxx > 112 else x
    cp = int(round(sx * 84 / 256))
    best = (-9, 0, 0)
    P = pic.astype(float)
    for tpl in tpls:
        th, tw = tpl.shape
        tz = tpl - 137.0
        tn = np.sqrt((tz ** 2).sum())
        for c in range(max(0, cp - 5), min(84 - tw, cp + 5) + 1):
            for r in range(4, 73 - th + 1):
                w = P[r:r + th, c:c + tw] - 137.0
                # similarity: negative SSD normalised by template energy
                s = 1.0 - ((w - tz) ** 2).sum() / (tn ** 2)
                if s > best[0]:
                    best = (s, r, c)
    return best[1], best[2], best[0]
if __name__ == "__main__":
    import sys
    sys.path.insert(0, "work")
    from viz import write_png, strip
    t = np.load("log/calls/000/trace.npz")
    ep = t["episode"]; st = t["step"]; pic = t["picture"]; x = t["x_before"]
    e, s0, s1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    m = np.flatnonzero(ep == e)
    maxx = np.maximum.accumulate(x[m])
    out = []
    for j, i in enumerate(m):
        if s0 <= st[i] <= s1:
            r, c, s = locate(pic[i], x[i], maxx[j])
            print(st[i], x[i], "row", r, "col", c, "score %.2f" % s)
            p = pic[i].copy()
            p[r:r + 6, max(c - 2, 0)] = 255; p[r:r + 6, min(c + 7, 83)] = 0   # markers left/right of the box
            out.append(p)
    write_png(f"work/loc_{e}_{s0}_{s1}.png", strip(np.array(out), scale=5, cols=4))
