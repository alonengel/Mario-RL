"""Approximate Mario position in the 84x84 picture (heuristic; validated by eye on rendered samples).

Camera model (SMB1 ScrollHandler, approximated per 4-frame decision): the camera never moves left; when Mario's
screen x reaches >= 80 it scrolls by about (dx - frames-with-2px-moves) while screen x < 112, and by dx when >= 112.
Mario's predicted picture column (left edge of 16 px sprite) = (x - camera) * 84 / 256.
Rows: in a column band around that column, 'Mario-like' pixels (|v-137|>=12, v<=178, v!=120 (hill fill)) are
collected, rows covered by known static objects (blocks, pipes) are masked, and the row-run with most pixels is Mario.
Picture rows: ground top = row 72; 1 tile = 16 screen px = 5.6 rows."""
import numpy as np

SKY = 137
ROWS_PER_TILE = 84 / 240 * 16
GROUND_ROW = 72
# (x0, x1, top_row, bottom_row) of static solid objects in level coordinates (approximate, 1-1 first part)
BLOCKS = [(256, 272, 50, 56), (320, 400, 50, 56), (352, 368, 28, 34)]
PIPES = [(448, 480, 2), (608, 640, 3), (736, 768, 4), (912, 944, 4)]


def pipe_top_row(h):
    return int(round(GROUND_ROW - h * ROWS_PER_TILE))


def camera_track(x, ep):
    N = len(x)
    cam = np.zeros(N)
    for e in np.unique(ep):
        m = np.flatnonzero(ep == e)
        c = 0.0
        for k, i in enumerate(m):
            if k > 0:
                dx = x[i] - x[m[k - 1]]
                s_prev = x[m[k - 1]] - c
                if dx > 0:
                    s_new = s_prev + dx
                    if s_new >= 80:
                        if s_new >= 112:
                            c = max(c, x[i] - 112)
                        else:
                            sc = dx - min(4, max(0, dx - 4))
                            sc = min(sc, s_new - 80) if s_prev < 80 else sc
                            c = c + max(sc, 0)
            cam[i] = c
    return cam


def _dilate(b):
    d = b.copy()
    d[1:] |= b[:-1]
    d[:-1] |= b[1:]
    e = d.copy()
    e[:, 1:] |= d[:, :-1]
    e[:, :-1] |= d[:, 1:]
    return e


def detect(pic, x, cam, prev_center=None):
    """Return (top_row, bottom_row, npix, support_row) for one frame. support_row = row of the solid surface
    directly under Mario's predicted columns (ground 72 or pipe top)."""
    col = (x - cam) * 84 / 256
    c0 = int(max(0, np.floor(col - 1)))
    c1 = int(min(84, np.ceil(col + 6.5)))
    if c1 <= c0:
        return -1, -1, 0, GROUND_ROW
    full = pic.astype(np.int16)
    bright = _dilate(_dilate(full > 178))      # clouds, bushes, goomba eyes/feet
    hill = _dilate((full == 120) | (full < 80))  # hill fill, hill spots/outlines, brick darks
    sub = full[:, c0:c1]
    mask = (np.abs(sub - SKY) >= 12) & (sub <= 178) & (sub >= 92) & ~bright[:, c0:c1] & ~hill[:, c0:c1]
    mask[:20] = False
    mask[GROUND_ROW:] = False
    # level x covered by the band
    lx0, lx1 = cam + c0 * 256 / 84, cam + c1 * 256 / 84
    for (a, b, r0, r1) in BLOCKS:
        if lx1 > a and lx0 < b:
            mask[r0:r1 + 1] = False
    support = GROUND_ROW
    for (a, b, h) in PIPES:
        if lx1 > a and lx0 < b:
            tr = pipe_top_row(h)
            if x + 13 > a and x < b:
                # Mario above the pipe: everything from the pipe top down is pipe
                mask[tr:] = False
                support = tr
            else:
                # Mario beside the pipe: mask only the pipe's own columns
                pc0 = int(np.floor((a - cam) * 84 / 256)) - c0
                pc1 = int(np.ceil((b - cam) * 84 / 256)) - c0
                pc0, pc1 = max(pc0, 0), min(pc1, c1 - c0)
                if pc1 > pc0:
                    mask[tr:, pc0:pc1] = False
    rows = mask.sum(1)
    # runs of rows with pixels (allow 1-row gaps)
    best, cur = None, None
    r = 20
    runs = []
    while r < GROUND_ROW:
        if rows[r] > 0:
            s = r
            tot = 0
            gap = 0
            while r < GROUND_ROW and (rows[r] > 0 or (gap == 0 and r + 1 < GROUND_ROW and rows[r + 1] > 0)):
                if rows[r] == 0:
                    gap += 1
                tot += rows[r]
                r += 1
            runs.append((tot, s, r - 1))
        r += 1
    if not runs:
        return -1, -1, 0, support
    if prev_center is None:
        tot, s, e = max(runs)
    else:
        def score(r):
            d = abs((r[1] + r[2]) / 2 - prev_center)
            return r[0] - 0.3 * d - 3.0 * max(0.0, d - 7)
        tot, s, e = max(runs, key=score)
    return s, e, tot, support


def track(pic, x, ep):
    cam = camera_track(x, ep)
    out = np.zeros((len(x), 4), int)
    prev = None
    for i in range(len(x)):
        if i > 0 and ep[i] != ep[i - 1]:
            prev = None
        r = detect(pic[i], x[i], cam[i], prev)
        out[i] = r
        prev = (r[0] + r[1]) / 2 if r[0] >= 0 else prev
    return cam, out
