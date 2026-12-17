"""Estimate Mario's height above ground from the recorded pictures (frames with x in 400..960).

Method: sky value is 137. Camera left edge (level x) is modelled as cam = max(0, running max of x - 112) within an
episode (the view never scrolls left; while running right Mario sits at screen x ~110-113). This is checked against
the pipe positions found in the picture (pipe 2 lip left edge = level x 608, pipe 3 = 736, pipe 4 = 912).
Mario's columns = (x - cam) * 84/256 - 1 .. +5. Mario's head row = topmost DARK pixel (value < 128; Mario's cap/hair
is dark, the white score pop-up after a stomp is not) in rows 28..72 in his columns that is not part of a pipe.
Height of feet above ground (px) = (72.8 - (head_row + 5.6)) * 240/84 (about +-3 px; ~+5 px bias when falling).
Writes marioy.npz with arrays over all trace rows: cam, cam_pipe (from pipes), mcol, head, height (nan if unknown).
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SKY = 137
ROWPX = 240.0 / 84.0
COLPX = 256.0 / 84.0
GROUND = 72.8


def pipes(p):
    """Return list of (lip_left_col, lip_right_col, top_row, body_left, body_right) of pipes visible in picture p."""
    blk = p[62:71].astype(np.int16)
    nonsky = np.abs(blk - SKY) > 2
    uniform = (blk.max(0) - blk.min(0)) <= 3
    body = nonsky.all(0) & uniform
    out = []
    c = 0
    while c < 84:
        if body[c]:
            c0 = c
            while c < 84 and (body[c] or (c + 1 < 84 and body[c + 1])):  # allow 1-col gaps
                c += 1
            c1 = c - 1
            if c1 - c0 + 1 >= 6 or (c0 == 0 and c1 - c0 + 1 >= 2) or (c1 == 83 and c1 - c0 + 1 >= 2):
                tops = []
                for cc in range(c0, c1 + 1):  # top row of the non-sky run above row 62, median over body columns
                    rr = 62
                    while rr > 20 and abs(int(p[rr - 1, cc]) - SKY) > 2:
                        rr -= 1
                    tops.append(rr)
                r = int(np.floor(np.median(tops)))
                lr = min(r + 2, 71)
                l0 = c0
                while l0 > 0 and l0 > c0 - 2 and abs(int(p[lr, l0 - 1]) - SKY) > 2:
                    l0 -= 1
                l1 = c1
                while l1 < 83 and l1 < c1 + 2 and abs(int(p[lr, l1 + 1]) - SKY) > 2:
                    l1 += 1
                out.append((l0, l1, r, c0, c1))
        else:
            c += 1
    return out


def mario_head(p, mc):
    """Topmost dark non-pipe row in Mario's column band (mc = Mario's left col, float)."""
    pp = pipes(p)
    c0 = max(int(np.floor(mc)) - 1, 0)
    c1 = min(int(np.ceil(mc)) + 5, 83)
    if c0 > c1:
        return np.nan, pp
    mask = p[28:73, c0:c1 + 1].astype(np.int16) < 128
    for (l0, l1, top, b0, b1) in pp:
        # lip: rows top-1 .. top+6, cols spanning the 2-tile (10.5 col) lip, +-1
        lo, hi = max(min(l0, b1 - 11) - 1, c0), min(max(l1, b0 + 11) + 1, c1)
        if lo <= hi:
            mask[max(top - 1 - 28, 0):max(top + 7 - 28, 0), lo - c0:hi - c0 + 1] = False
        # body: rows top+7 .. 72, body cols +-1
        lo, hi = max(b0 - 1, c0), min(b1 + 1, c1)
        if lo <= hi:
            mask[max(top + 7 - 28, 0):, lo - c0:hi - c0 + 1] = False
    rows = np.flatnonzero(mask.any(1))
    return (rows[0] + 28 if len(rows) else np.nan), pp


def main():
    t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
    ep, x, pic = t["episode"], t["x_before"], t["picture"]
    N = len(ep)
    cam = np.full(N, np.nan)
    cam_pipe = np.full(N, np.nan)
    head = np.full(N, np.nan)
    mcol = np.full(N, np.nan)
    for e in np.unique(ep):
        m = np.flatnonzero(ep == e)
        cam[m] = np.maximum(0, np.maximum.accumulate(x[m]) - 112)
    for i in np.flatnonzero((x >= 400) & (x <= 960)):
        p = pic[i]
        mc = (x[i] - cam[i]) / COLPX
        mcol[i] = mc
        hd, pp = mario_head(p, mc)
        head[i] = hd
        best = None
        for (l0, l1, top, b0, b1) in pp:
            if b1 - b0 + 1 < 8 or l0 == 0:
                continue
            lip_px = l0 * COLPX
            for lx, (t0, t1) in ((448, (59, 63)), (608, (53, 57)), (736, (48, 52)), (912, (48, 52))):
                if t0 <= top <= t1:
                    c_ = lx - lip_px
                    if best is None or abs(c_ - cam[i]) < abs(best - cam[i]):
                        best = c_
        if best is not None:
            cam_pipe[i] = best
    height = (GROUND - (head + 5.6)) * ROWPX
    np.savez(ROOT / "work" / "agents" / "pipe3" / "marioy.npz", cam=cam, cam_pipe=cam_pipe, mcol=mcol, head=head,
             height=height)
    ok = np.isfinite(cam_pipe)
    d = cam_pipe[ok] - cam[ok]
    print("frames with pipe-based camera:", ok.sum(), " cam_pipe - cam: median %.1f, |d|>6: %d" % (np.median(d), (np.abs(d) > 6).sum()))
    print("height estimated:", np.isfinite(head).sum(), "of", ((x >= 400) & (x <= 960)).sum())


if __name__ == "__main__":
    main()
