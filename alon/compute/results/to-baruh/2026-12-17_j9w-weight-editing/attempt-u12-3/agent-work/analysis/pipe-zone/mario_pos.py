"""Estimate Mario's screen position (column and top row) in every recorded picture of the pipe zone.

Method (pictures only, no emulator):
  1. Pipes are found by the dark horizontal line under the pipe rim (row 55 for the 4-tile pipes 3/4, row 61 for the
     3-tile pipe 2, row 66 for pipe 1): a run of >= 6 pixels < 100. rimL = left column of the rim.
  2. Which pipe it is follows from the rim row and from Mario's x (Mario's screen x must be 0..240).
     scroll = pipe_level_x - rimL * 3.0476.
  3. Mario's left column ~ (x - scroll)/3.0476 + 1.6 (calibrated on frames where Mario stands at the pipe-3 base).
  4. In Mario's column band (4 columns), the topmost row (30..72) whose pixel differs from sky (137) by >= 8 and is not a
     pipe pixel (pipe columns below the rim top are masked) is Mario's top row. On flat ground a standing Mario has top
     row ~66-67; on top of pipe 3/4 ~44-45; on top of pipe 2 ~49-50.
Writes work/analysis/pipe-zone/mario_pos.npz with arrays over ALL trace rows (nan where not estimated):
  scroll, mcol, top, nbad (diagnostic).
"""
import numpy as np

from pz import HERE, load_trace

PX = 256 / 84.0
PIPES = {  # name: (level x of rim left edge, dark-line row, rim-top row)
    1: (448, 66, 61),
    2: (608, 61, 55),
    3: (736, 55, 50),
    4: (912, 55, 50),
}


def runs_below(row, thr=100, minlen=6):
    m = row < thr
    out, c = [], 0
    while c < len(m):
        if m[c]:
            s = c
            while c < len(m) and m[c]:
                c += 1
            if c - s >= minlen:
                out.append((s, c - 1))
        else:
            c += 1
    return out


def find_pipes(pic):
    """list of (pipe_candidates, rimL) for each rim line found; rimL may be estimated from the run's right end."""
    found = []
    for line_row, names in ((55, (3, 4)), (61, (2,)), (66, (1,))):
        for s, e in runs_below(pic[line_row].astype(int), thr=105, minlen=5):
            if e - s > 12:  # too long for a single rim (e.g. merged with something) -> skip
                continue
            # the dark line spans rimL+1 .. rimL+10; its right end is the more reliable anchor
            rim_l = e - 10 if e < 83 else s - 1
            found.append((names, rim_l, line_row))
    return found


def estimate(pic, x):
    cands = []
    for names, rim_l, line_row in find_pipes(pic):
        for n in names:
            px, _, _ = PIPES[n]
            scroll = px - rim_l * PX
            sx = x - scroll
            if -4 <= sx <= 244:
                cands.append((scroll, n, rim_l))
    if not cands:
        return None
    scrolls = np.array([c[0] for c in cands])
    # consensus: the candidate with most agreeing candidates (within 8 px); ties -> Mario screen x closest to 100
    support = np.array([(np.abs(scrolls - s) <= 8).sum() for s in scrolls])
    score = support * 1000 - np.abs((x - scrolls) - 100)
    best = scrolls[int(np.argmax(score))]
    good = np.abs(scrolls - best) <= 8
    scroll = float(scrolls[good].mean())
    return scroll, [c for c, g in zip(cands, good) if g]


def components(m):
    """8-connected components of a boolean mask -> label array (0 = background)."""
    lab = np.zeros(m.shape, np.int32)
    k = 0
    H, W = m.shape
    for r0 in range(H):
        for c0 in range(W):
            if m[r0, c0] and not lab[r0, c0]:
                k += 1
                stack = [(r0, c0)]
                lab[r0, c0] = k
                while stack:
                    r, c = stack.pop()
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            rr, cc = r + dr, c + dc
                            if 0 <= rr < H and 0 <= cc < W and m[rr, cc] and not lab[rr, cc]:
                                lab[rr, cc] = k
                                stack.append((rr, cc))
    return lab, k


def mario_top(pic, mcol, pipes_used, scroll):
    c0 = int(np.floor(mcol))
    cols = [c for c in range(c0, c0 + 4) if 0 <= c < 84]
    if not cols:
        return np.nan
    p = pic.astype(int)
    mask = np.zeros((84, 84), bool)
    for n, (px, _, rim_top) in PIPES.items():
        rl = (px - scroll) / PX
        a, b = int(np.floor(rl)), int(np.ceil(rl + 32 / PX))
        mask[rim_top:73, max(0, a):max(0, min(84, b + 1))] = True
        mask[rim_top:rim_top + 6, max(0, a - 1):max(0, min(84, b + 2))] = True  # the rim is wider than the body
    dev = (np.abs(p - 137) >= 8) & ~mask
    dev[:14] = False
    dev[73:] = False
    lab, k = components(dev)
    # drop clouds / bushes (contain very bright pixels) and wide static things (hills)
    keep = np.zeros(k + 1, bool)
    for j in range(1, k + 1):
        rr, cc = np.nonzero(lab == j)
        if p[rr, cc].max() > 195 or (cc.max() - cc.min()) > 9:
            continue
        keep[j] = True
    ok = keep[lab] & dev
    for r in range(14, 73):
        if ok[r, cols].any():
            return r
    # fallback: Mario merged with a bright object (bush). If nothing deviates above row 65 in his band, he is at
    # ground level -> report 66 (flagged by the caller as a fallback value).
    band = dev[30:65][:, cols] & (p[30:65][:, cols] <= 195)
    if not band.any():
        return 66.0
    return np.nan


def candidates(pic, x):
    out = []
    for names, rim_l, line_row in find_pipes(pic):
        for n in names:
            s = PIPES[n][0] - rim_l * PX
            if -4 <= x - s <= 244:
                out.append(s)
    return np.array(out)


def main():
    t, res = load_trace(0)
    n = len(t["episode"])
    scroll = np.full(n, np.nan)
    mcol = np.full(n, np.nan)
    top = np.full(n, np.nan)
    x = t["x_before"]
    zone = (x >= 520) & (x <= 980)
    for e in range(30):
        rows = np.flatnonzero((t["episode"] == e) & zone)
        prev = None
        for i in rows:
            pic = t["picture"][i]
            c = candidates(pic, int(x[i]))
            if prev is None:
                if len(c) == 0:
                    continue
                s = float(c[np.argmin(np.abs((x[i] - c) - 100))])
            else:
                c = c[(c >= prev - 6) & (c <= prev + 40)]  # the view never scrolls back; <= 40 px per decision
                s = float(c[np.argmin(np.abs(c - prev))]) if len(c) else prev
            s = max(s, prev) if prev is not None else s
            prev = s
            scroll[i] = s
            mcol[i] = (x[i] - s) / PX + 1.6
            top[i] = mario_top(pic, mcol[i], None, s)
    sel = np.flatnonzero(zone)
    np.savez(HERE / "mario_pos.npz", scroll=scroll, mcol=mcol, top=top)
    ok = np.isfinite(top[sel])
    print("zone rows", len(sel), "with scroll", int(np.isfinite(scroll[sel]).sum()), "with top", int(ok.sum()))
    print("top-row histogram (zone):", np.unique(top[sel][ok].astype(int), return_counts=True))


if __name__ == "__main__":
    main()
