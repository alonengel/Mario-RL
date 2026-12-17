"""Shared helpers for the far-level analysis (x > 1560), area work/analysis/far. Offline only; never plays.

- load(call): result, trace, state table (work/analysis/state/state_CALL.npz)
- short(a): action short name; A_ACT / NONA_ACT / L_ACT
- draw_text(img, r, c, text, val, scale): tiny 3x5 font (copied from late/latelib.py)
- weights: base(), step(n) (n = 1, 2, 3 -> work/try1/2/3.npz), load_weights(path)
- a_pref(q)
- No bytecode is written anywhere (sys.dont_write_bytecode), so importing other areas' modules creates no files.
"""
import sys

sys.dont_write_bytecode = True
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from util import load_call, NAMES, write_png, montage, load_weights, qh, obs_for, valid_rows, stack_index, features  # noqa: E402,F401

S = 256 / 84      # screen px per picture column
SY = 240 / 84     # screen px per picture row
A_ACT = [2, 4, 5, 7, 9]
NONA_ACT = [0, 1, 3, 6, 8, 10, 11]
L_ACT = [6, 7, 8, 9]
SHORT = {0: "N", 1: "R", 2: "RA", 3: "RB", 4: "RAB", 5: "A", 6: "L", 7: "LA", 8: "LB", 9: "LAB", 10: "D", 11: "U"}


def short(a):
    return SHORT[int(a)]


def load(call):
    res, tr = load_call(call)
    z = dict(np.load(ROOT / "work" / "analysis" / "state" / f"state_{call:03d}.npz"))
    return res, tr, z


def base():
    return load_weights(ROOT / "base.npz")


def step(n):
    return load_weights(ROOT / "work" / f"try{n}.npz")


def a_pref(q):
    q = np.asarray(q)
    return q[..., A_ACT].max(-1) - q[..., NONA_ACT].max(-1)


def col_to_x(cam, col):
    """level x of the centre of picture column col."""
    return cam + (col + 0.5) * S - 0.5


FONT = {
    "0": ["111", "101", "101", "101", "111"], "1": ["010", "110", "010", "010", "111"],
    "2": ["111", "001", "111", "100", "111"], "3": ["111", "001", "111", "001", "111"],
    "4": ["101", "101", "111", "001", "001"], "5": ["111", "100", "111", "001", "111"],
    "6": ["111", "100", "111", "101", "111"], "7": ["111", "001", "010", "010", "010"],
    "8": ["111", "101", "111", "101", "111"], "9": ["111", "101", "111", "001", "111"],
    "-": ["000", "000", "111", "000", "000"], "+": ["000", "010", "111", "010", "000"],
    " ": ["000", "000", "000", "000", "000"], ".": ["000", "000", "000", "000", "010"],
    "A": ["010", "101", "111", "101", "101"], "B": ["110", "101", "110", "101", "110"],
    "R": ["110", "101", "110", "101", "101"], "L": ["100", "100", "100", "100", "111"],
    "N": ["101", "111", "111", "111", "101"], "U": ["101", "101", "101", "101", "111"],
    "D": ["110", "101", "101", "101", "110"], "x": ["000", "101", "010", "101", "000"],
    "s": ["011", "100", "010", "001", "110"], "*": ["000", "101", "010", "101", "000"],
    "G": ["111", "100", "101", "101", "111"], "^": ["010", "101", "000", "000", "000"],
    "v": ["000", "000", "101", "101", "010"], "q": ["111", "101", "111", "001", "001"],
    "a": ["000", "111", "011", "101", "111"], "P": ["110", "101", "110", "100", "100"],
    "h": ["100", "100", "111", "101", "101"], "r": ["000", "110", "100", "100", "100"],
    "/": ["001", "001", "010", "100", "100"], "=": ["000", "111", "000", "111", "000"],
    "E": ["111", "100", "110", "100", "111"], "o": ["000", "111", "101", "101", "111"],
    "c": ["000", "111", "100", "100", "111"], "e": ["111", "100", "111", "100", "111"],
    "k": ["101", "101", "110", "101", "101"], "|": ["010", "010", "010", "010", "010"],
    "K": ["101", "101", "110", "101", "101"], "O": ["111", "101", "101", "101", "111"],
    "Q": ["111", "101", "101", "110", "011"], "S": ["111", "100", "111", "001", "111"],
    "T": ["111", "010", "010", "010", "010"], "C": ["111", "100", "100", "100", "111"],
    "H": ["101", "101", "111", "101", "101"], "I": ["111", "010", "010", "010", "111"],
    "M": ["101", "111", "111", "101", "101"], "W": ["101", "101", "111", "111", "101"],
    "Y": ["101", "101", "010", "010", "010"], "F": ["111", "100", "110", "100", "100"],
    "V": ["101", "101", "101", "101", "010"], "X": ["101", "101", "010", "101", "101"],
    "i": ["010", "000", "010", "010", "010"], "n": ["000", "110", "101", "101", "101"],
    "t": ["010", "111", "010", "010", "011"], "p": ["000", "110", "101", "110", "100"],
    "m": ["000", "111", "111", "101", "101"], "d": ["001", "001", "111", "101", "111"],
    "l": ["010", "010", "010", "010", "011"], "g": ["000", "111", "101", "011", "110"],
    "?": ["111", "001", "011", "000", "010"], "(": ["001", "010", "010", "010", "001"],
    ")": ["100", "010", "010", "010", "100"], ":": ["000", "010", "000", "010", "000"],
    "f": ["011", "100", "110", "100", "100"], "u": ["000", "101", "101", "101", "111"],
    "b": ["100", "100", "110", "101", "110"], "y": ["000", "101", "111", "001", "110"],
}


def draw_text(img, r, c, text, val=255, scale=1):
    for k, ch in enumerate(text):
        g = FONT.get(ch, FONT[" "])
        for i in range(5):
            for j in range(3):
                if g[i][j] == "1":
                    rr, cc = r + i * scale, c + (k * 4 + j) * scale
                    if 0 <= rr < img.shape[0] and 0 <= cc < img.shape[1]:
                        img[rr:rr + scale, cc:cc + scale] = val
    return img


def ep_rows(tr, e, lo=None, hi=None):
    m = tr["episode"] == e
    if lo is not None:
        m &= tr["step"] >= lo
    if hi is not None:
        m &= tr["step"] < hi
    return np.flatnonzero(m)


def tag(z, i):
    if z["on_ground"][i]:
        g = "G"
    elif z["ascending"][i]:
        g = "^"
    elif z["descending"][i]:
        g = "v"
    else:
        g = "-"
    return g + ("CJ" if z["can_jump"][i] else "  ")
