"""Shared helpers for the pipe-zone analysis (offline, recorded data only)."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from common import NAMES, load_trace, load_weights  # noqa: E402,F401
from png import montage, save_png, upscale  # noqa: E402,F401

HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
HAS_L = np.array([a in (6, 7, 8, 9) for a in range(12)])
HAS_R = np.array([a in (1, 2, 3, 4) for a in range(12)])
SHORT = ["0", "R", "RA", "RB", "RAB", "A", "L", "LA", "LB", "LAB", "D", "U"]

# 3x5 bitmap font for legends stamped into montages
_F = {
    "0": "111101101101111", "1": "010110010010111", "2": "111001111100111", "3": "111001111001111",
    "4": "101101111001001", "5": "111100111001111", "6": "111100111101111", "7": "111001001001001",
    "8": "111101111101111", "9": "111101111001111", "R": "110101110101101", "A": "010101111101101",
    "B": "110101110101110", "L": "100100100100111", "U": "101101101101111", "D": "110101101101110",
    "+": "000010111010000", "-": "000000111000000", ":": "000010000010000", " ": "000000000000000",
    "*": "000101010101000", "N": "101111111111101", "Q": "010101101110011", "X": "101101010101101",
    "P": "111101111100100", "E": "111100111100111", ".": "000000000000010",
}


def stamp(img, text, y, x, val=255, bg=0):
    """Write text (3x5 font, 1px spacing) into a 2D/3D uint8 image at (y, x), with a background box."""
    h, w = img.shape[:2]
    tw = 4 * len(text) + 1
    y0, x0 = max(0, y - 1), max(0, x - 1)
    img[y0:min(h, y + 6), x0:min(w, x + tw)] = bg
    for k, ch in enumerate(text):
        bits = _F.get(ch.upper(), _F[" "])
        for i in range(5):
            for j in range(3):
                if bits[i * 3 + j] == "1":
                    yy, xx = y + i, x + 4 * k + j
                    if 0 <= yy < h and 0 <= xx < w:
                        img[yy, xx] = val
    return img


def episode_rows(t, e):
    return np.flatnonzero(t["episode"] == e)


def a_released_before(act, rows, p):
    """True if the decision before position p (same episode) did not hold A (so A at p is a fresh press)."""
    return p == 0 or not HAS_A[act[rows[p - 1]]]
