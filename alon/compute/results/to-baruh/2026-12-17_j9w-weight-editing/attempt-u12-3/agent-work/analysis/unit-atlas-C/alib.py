"""Shared helpers for unit-atlas-C (analysis only; no game play, no fitting)."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from common import NAMES, ROOT, cached_features, load_trace, load_weights, stack_index  # noqa: E402,F401
from png import save_png  # noqa: E402,F401

UNITS = [129, 335, 349, 367, 471, 343, 79, 170, 389, 92, 310, 411, 213, 227, 429, 15, 89, 370, 329, 510, 298, 26]
HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])


def load_all():
    t, res = load_trace(0)
    rows, feat = cached_features(0)
    w = load_weights(ROOT / "base.npz")
    n = len(t["episode"])
    ep, x = t["episode"], t["x_before"].astype(np.int64)
    q = t["q"].astype(np.float32)
    qmax = q.max(1)
    timeout_eps = sorted(r["episode"] for r in res["episodes"] if r["end"] == "time_limit")
    is_to = np.isin(ep, timeout_eps)
    # per-row derived variables
    pos = np.zeros(n, np.int64)
    runmax = np.zeros(n, np.int64)
    dx_next = np.zeros(n, np.int64)  # x(i+1) - x(i) inside episode (0 at episode end)
    dx_prev = np.zeros(n, np.int64)  # x(i) - x(i-1)
    a_streak = np.zeros(n, np.int64)  # consecutive previous decisions (before i) holding A
    stuck = np.zeros(n, bool)  # timeout episode, after the final progress of the running max x
    for e in np.unique(ep):
        r = np.flatnonzero(ep == e)
        pos[r] = np.arange(len(r))
        xe = x[r]
        rm = np.maximum.accumulate(xe)
        runmax[r] = rm
        dx_next[r[:-1]] = np.diff(xe)
        dx_prev[r[1:]] = np.diff(xe)
        act = t["action"][r]
        s = 0
        for k in range(len(r)):
            a_streak[r[k]] = s
            s = s + 1 if HAS_A[act[k]] else 0
        if e in timeout_eps:
            last_gain = np.flatnonzero(np.diff(rm) > 0)
            k0 = (last_gain[-1] + 1) if len(last_gain) else 0
            stuck[r[k0:]] = True
    # rough screen column of Mario in the picture: camera never scrolls back; Mario sits ~112 screen px when scrolling
    cam = np.maximum(0, runmax - 112)
    scr_col = (x - cam) * 84.0 / 256.0
    d = dict(t=t, res=res, rows=rows, feat=feat, w=w, ep=ep, x=x, q=q, qmax=qmax, low=qmax <= 5, high=qmax > 50,
             is_to=is_to, timeout_eps=timeout_eps, pos=pos, runmax=runmax, dx_next=dx_next, dx_prev=dx_prev,
             a_streak=a_streak, stuck=stuck, scr_col=scr_col, h=t["hidden"].astype(np.float32))
    return d


# ---------------------------------------------------------------- tiny 3x5 bitmap font
_G = {
    "0": "111101101101111", "1": "010110010010111", "2": "111001111100111", "3": "111001111001111",
    "4": "101101111001001", "5": "111100111001111", "6": "111100111101111", "7": "111001001001001",
    "8": "111101111101111", "9": "111101111001111", ".": "000000000000010", "-": "000000111000000",
    "+": "000010111010000", ":": "000010000010000", "*": "101010101000000", " ": "000000000000000",
    "e": "111100111100111", "x": "101101010101101", "h": "100100111101101", "q": "111101111001001",
    "R": "110101110101101", "A": "010101111101101", "B": "110101110101110", "L": "100100100100111",
    "n": "000110101101101", "o": "000111101101111", "p": "111101111100100", "d": "001001111101111",
    "w": "101101101111101", "u": "000101101101111", "s": "011100010001110", "t": "010111010010011",
    "m": "000111111101101", "a": "000011101101011", "c": "000111100100111", "k": "101101110101101",
    "i": "010000010010010", "g": "111101111001111", "r": "000111100100100", "l": "010010010010010",
    "f": "011010111010010", "/": "001001010100100", "=": "000111000111000", "(": "010100100100010",
    ")": "010001001001010", "M": "101111111101101", "O": "111101101101111", "T": "111010010010010",
    "P": "111101111100100", "W": "101101101111101", "D": "110101101101110", "S": "111100111001111",
    "C": "111100100100111", "N": "101111111111101", "H": "101101111101101", "I": "111010010010111",
    "E": "111100111100111", "F": "111100111100100", "G": "111100101101111", "U": "101101101101111",
    "K": "101101110101101", "V": "101101101101010", "X": "101101010101101", "Y": "101101010010010",
    "Z": "111001010100111", "J": "001001001101111", "Q": "111101101111001", "v": "000101101101010",
    "y": "101101111001111", "b": "100100111101111", "j": "001000001101111", "z": "000111010100111",
    ">": "100010001010100", "<": "001010100010001", "|": "010010010010010", "%": "101001010100101",
}


def draw_text(img, y, x, text, color=(255, 255, 255), scale=2):
    """Draw text into an HxWx3 uint8 image in place."""
    for ch in text:
        g = _G.get(ch, _G.get(ch.lower(), _G[" "]))
        for k, bit in enumerate(g):
            if bit == "1":
                r, c = divmod(k, 3)
                y0, x0 = y + r * scale, x + c * scale
                if 0 <= y0 < img.shape[0] - scale + 1 and 0 <= x0 < img.shape[1] - scale + 1:
                    img[y0:y0 + scale, x0:x0 + scale] = color
        x += 4 * scale
    return img


def gray_rgb(pic, scale):
    im = np.repeat(np.repeat(pic, scale, 0), scale, 1)
    return np.stack([im] * 3, -1).astype(np.uint8)


def box(img, y0, x0, y1, x1, color, th=2):
    """Outline rectangle [y0,y1) x [x0,x1) in place."""
    H, W = img.shape[:2]
    y0, x0, y1, x1 = max(0, y0), max(0, x0), min(H, y1), min(W, x1)
    img[y0:y0 + th, x0:x1] = color
    img[y1 - th:y1, x0:x1] = color
    img[y0:y1, x0:x0 + th] = color
    img[y0:y1, x1 - th:x1] = color


def heat_rgb(m, size, signed=True):
    """7x7 (or kxk) map -> size x size RGB: red positive, blue negative (signed) or white-red (unsigned)."""
    m = np.asarray(m, np.float64)
    k = m.shape[0]
    s = size // k
    mx = np.abs(m).max() + 1e-9
    out = np.zeros((k * s, k * s, 3), np.uint8)
    for r in range(k):
        for c in range(k):
            v = m[r, c] / mx
            if signed:
                col = (255, int(255 * (1 - v)), int(255 * (1 - v))) if v >= 0 else (int(255 * (1 + v)), int(255 * (1 + v)), 255)
            else:
                v = max(v, 0)
                col = (255, int(255 * (1 - v)), int(255 * (1 - v)))
            out[r * s:(r + 1) * s, c * s:(c + 1) * s] = col
    # grid lines
    out[::s, :] = 90
    out[:, ::s] = 90
    pad = np.full((size, size, 3), 60, np.uint8)
    pad[:k * s, :k * s] = out
    return pad


def labelled(tile, lines, strip=28, scale=2):
    H, W = tile.shape[:2]
    out = np.zeros((H + strip, W, 3), np.uint8)
    out[:H] = tile
    for i, ln in enumerate(lines[:2]):
        draw_text(out, H + 2 + i * 13, 2, ln, scale=scale)
    return out


def grid(tiles, cols, pad=3, fill=40):
    h, w = tiles[0].shape[:2]
    nr = (len(tiles) + cols - 1) // cols
    out = np.full((nr * (h + pad) + pad, cols * (w + pad) + pad, 3), fill, np.uint8)
    for i, im in enumerate(tiles):
        r, c = divmod(i, cols)
        out[pad + r * (h + pad): pad + r * (h + pad) + im.shape[0], pad + c * (w + pad): pad + c * (w + pad) + im.shape[1]] = im
    return out
