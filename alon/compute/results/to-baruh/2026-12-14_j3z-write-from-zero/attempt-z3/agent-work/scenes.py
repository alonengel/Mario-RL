"""Hand-made maps to check a network (no game is played): scene builders shared by the test files."""
import json
import sys

import numpy as np

from netlib import run


def ground():
    g = np.zeros((13, 16), np.uint8)
    g[11:13, :] = 1
    return g


def scene(mario_rows, col=7, edit=None, big=False, cols=None, edits=None):
    """4 maps; mario_rows = Mario's row in frames 0..3; edit(g) is applied to all 4 maps, edits[f] to frame f."""
    maps = []
    for f, r in enumerate(mario_rows):
        g = ground()
        if edit:
            edit(g)
        if edits and edits[f]:
            edits[f](g)
        c = cols[f] if cols else col
        if r is not None:
            g[r, c] = 3
            if big:
                g[r - 1, c] = 3
        maps.append(g)
    return np.stack(maps)


def pipe(c, h):
    def e(g):
        g[11 - h:11, c:c + 2] = 1
    return e


def enemy(r, c):
    def e(g):
        g[r, c] = 2
    return e


def pit(c0, c1):
    def e(g):
        g[11:13, c0:c1 + 1] = 0
    return e


def block(r, c):
    def e(g):
        g[r, c] = 1
    return e


def stairs(c0, n, top=1):
    """n steps going up from column c0 (heights 1..n), the last one `top` columns wide."""
    def e(g):
        for k in range(n):
            g[11 - (k + 1):11, c0 + k] = 1
        for k in range(1, top):
            g[11 - n:11, c0 + n - 1 + k] = 1
    return e


def both(*es):
    def e(g):
        for x in es:
            x(g)
    return e


def check(w, cases, names=None, show=("R", "F", "T2", "T3")):
    maps = np.stack([c[1] for c in cases])
    q, h = run(w, maps)
    bad = 0
    for (name, _, want), qq, hh in zip(cases, q, h):
        act = int(qq[1] > qq[0])
        bad += act != want
        extra = ""
        if names:
            extra = " ".join(f"{n[1:]}{hh[names.index(n)]:.0f}" for n in names if n.startswith("d") and hh[names.index(n)] > 0)
            cut = [n for n in names if n.startswith("cut") and hh[names.index(n)] > 0]
            extra += " " + " ".join(cut)
        print(f"{'ok ' if act == want else 'BAD'} {name:46s} want {want} got {act}  q1-q0 {qq[1] - qq[0]:6.2f}  {extra}")
    print("failures:", bad)
    return bad


def load(path):
    w = dict(np.load(path))
    try:
        names = json.load(open(path.replace(".npz", ".names.json")))["hidden"]
    except FileNotFoundError:
        names = None
    return w, names
