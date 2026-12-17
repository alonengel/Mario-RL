"""Labelled montage of one episode's pictures (call 0 or 1), written to this folder's img/.
python work/analysis/pipe3-zone-v2/mont.py CALL EP FROM TO [STEP] [--scale K] [--cols C] --out NAME.png
Tile band, line 1: 'P<pos> X<x>' ; line 2: action[*] (green R-family, red L-family, white other), a square (cyan = fresh
A press, magenta = A held), 'Q<qmax>' ; line 3: 'A<run> <phase G/U/D/A/?> F<feet row> G<nearest Goomba offset>'.
Strip under the picture: cyan tick = Mario's column (from x and scroll S), yellow ticks = detected Goombas.
"""
import sys

import numpy as np

from p3c import HAS_A, HAS_L, HAS_R, HERE, PX, SHORT, load_trace, montage, save_png, upscale

_F = {
    "0": "111101101101111", "1": "010110010010111", "2": "111001111100111", "3": "111001111001111",
    "4": "101101111001001", "5": "111100111001111", "6": "111100111101111", "7": "111001001001001",
    "8": "111101111101111", "9": "111101111001111", "R": "110101110101101", "A": "010101111101101",
    "B": "110101110101110", "L": "100100100100111", "U": "101101101101111", "D": "110101101101110",
    "+": "000010111010000", "-": "000000111000000", ":": "000010000010000", " ": "000000000000000",
    "*": "000101010101000", "N": "101111111111101", "Q": "010101101110011", "X": "101101010101101",
    "P": "111101111100100", "E": "111100111100111", ".": "000000000000010", "G": "111100101101111",
    "F": "111100111100100", "H": "101101111101101", "O": "111101101101111", "?": "111001010000010",
    "T": "111010010010010", "C": "111100100100111", "I": "111010010010111", "W": "101101111111101",
}


def text(img, s, y, x, col, k=2):
    for n, ch in enumerate(s):
        bits = _F.get(ch.upper(), _F[" "])
        for i in range(5):
            for j in range(3):
                if bits[i * 3 + j] == "1":
                    yy, xx = y + i * k, x + (4 * n + j) * k
                    img[yy:yy + k, xx:xx + k] = col


def tile(t, L, P, rows, p, scale, crop=False):
    i = rows[p]
    S = L["S"][i]
    mc = (t["x_before"][i] - S) / PX
    c_lo = 0
    raw = t["picture"][i]
    if crop:  # rows 30..83, 56 columns around Mario
        c_lo = int(np.clip(round(mc) - 26, 0, 84 - 56))
        raw = raw[30:84, c_lo:c_lo + 56]
    pic = upscale(raw, scale)
    h, w = pic.shape
    band, strip = 44, 6
    out = np.zeros((band + h + strip, w, 3), np.uint8)
    out[band:band + h] = pic[:, :, None]
    out[:band] = 30
    out[band + h:] = 60
    a = int(t["action"][i])
    text(out, f"P{p} X{int(t['x_before'][i])}", 2, 2, (255, 255, 255))
    col = (90, 230, 90) if HAS_R[a] else (255, 80, 80) if HAS_L[a] else (255, 255, 255)
    s = SHORT[a] + ("*" if t["random"][i] else "")
    text(out, s, 16, 2, col)
    if HAS_A[a]:
        fresh = p == 0 or not HAS_A[int(t["action"][rows[p - 1]])]
        x0 = 2 + 8 * len(s) + 2
        out[16:26, x0:x0 + 8] = (0, 230, 230) if fresh else (230, 0, 230)
    text(out, f"Q{int(round(float(t['q'][i].max())))}", 16, 2 + 8 * (len(s) + 2) + 4, (230, 230, 120))
    run = 0
    for k in range(p, -1, -1):
        if HAS_A[int(t["action"][rows[k]])]:
            run += 1
        else:
            break
    g = L["gx"][i]
    off = g[np.isfinite(g)] - t["x_before"][i]
    off = off[(off > -120) & (off < 160)]
    gs = f" G{int(round(off[np.argmin(np.abs(off))]))}" if len(off) else ""
    text(out, f"A{run} {'GUDA?'[P['phase'][i]]} F{P['f'][i]}{gs}", 30, 2, (200, 200, 255))
    c0 = int(round((mc - c_lo) * scale))
    out[band + h:, max(0, c0):max(0, min(w, c0 + 5 * scale))] = (0, 230, 230)
    for gx in g[np.isfinite(g)]:
        gc = int(round(((gx - S + 6) / PX - c_lo) * scale))
        if 0 <= gc < w:
            out[band + h:, max(0, gc - 4):min(w, gc + 4)] = (255, 230, 0)
    return out


def main():
    argv = sys.argv[1:]
    crop = "--crop" in argv
    argv = [a for a in argv if a != "--crop"]
    opts = {"--scale": "3", "--cols": "6", "--out": None}
    for k in list(opts):
        if k in argv:
            j = argv.index(k)
            opts[k] = argv[j + 1]
            argv = argv[:j] + argv[j + 2:]
    call, e, a0, a1 = int(argv[0]), int(argv[1]), int(argv[2]), int(argv[3])
    step = int(argv[4]) if len(argv) > 4 else 1
    t, _ = load_trace(call)
    L = np.load(HERE / f"loc_{call:03d}.npz")
    P = np.load(HERE / f"lab_{call:03d}.npz")
    rows = np.flatnonzero(t["episode"] == e)
    a1 = min(a1, len(rows))
    ps = list(range(a0, a1, step))
    imgs = [tile(t, L, P, rows, p, int(opts["--scale"]), crop) for p in ps]
    out = opts["--out"] or f"c{call}_e{e}_{a0}_{a1}.png"
    path = HERE / "img" / out
    save_png(path, montage(imgs, cols=int(opts["--cols"])))
    print("saved", path, len(ps), "tiles")


if __name__ == "__main__":
    main()
