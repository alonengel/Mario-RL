"""Check on hand-made maps that the network of build1.py does what was meant (no game is played here)."""
import sys

import numpy as np

from netlib import run

w = dict(np.load(sys.argv[1] if len(sys.argv) > 1 else "work/try1.npz"))


def ground():
    g = np.zeros((13, 16), np.uint8)
    g[11:13, :] = 1
    return g


def scene(mario_rows, col=7, edit=None, big=False, cols=None):
    """4 maps; mario_rows = Mario's row in frames 0..3; edit(g) changes the newest... all 4 maps the same way."""
    maps = []
    for f, r in enumerate(mario_rows):
        g = ground()
        if edit:
            edit(g)
        c = cols[f] if cols else col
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


def both(*es):
    def e(g):
        for x in es:
            x(g)
    return e


def block(r, c):
    def e(g):
        g[r, c] = 1
    return e


cases = [
    ("flat ground, standing", scene([10] * 4), 0),
    ("pipe 2 ahead", scene([10] * 4, edit=pipe(9, 2)), 1),
    ("pipe 1 ahead", scene([10] * 4, edit=pipe(8, 2)), 1),
    ("pipe 3 ahead", scene([10] * 4, edit=pipe(10, 2)), 0),
    ("enemy 2 ahead", scene([10] * 4, edit=enemy(10, 9)), 1),
    ("enemy 1 ahead", scene([10] * 4, edit=enemy(10, 8)), 1),
    ("enemy 3 ahead", scene([10] * 4, edit=enemy(10, 10)), 0),
    ("enemy 2 ahead one row up", scene([10] * 4, edit=enemy(9, 9)), 1),
    ("enemy behind", scene([10] * 4, edit=enemy(10, 6)), 0),
    ("enemy far above", scene([10] * 4, edit=enemy(6, 8)), 0),
    ("pit 1 ahead", scene([10] * 4, edit=pit(8, 9)), 1),
    ("pit 2 ahead", scene([10] * 4, edit=pit(9, 10)), 0),
    ("rose in last decision", scene([10, 10, 10, 9]), 1),
    ("rose 3 decisions ago", scene([9, 8, 8, 8]), 1),
    ("hovering in the air", scene([8, 8, 8, 8]), 0),
    ("falling", scene([7, 7, 8, 9]), 0),
    ("just landed, enemy ahead", scene([8, 8, 9, 10], edit=enemy(10, 9)), 0),
    ("landed one decision ago, enemy ahead", scene([8, 9, 10, 10], edit=enemy(10, 9)), 1),
    ("fell 2 rows, just landed, pipe ahead", scene([6, 7, 8, 10], edit=pipe(8, 2)), 0),
    ("in the air, enemy ahead same row", scene([8, 8, 8, 8], edit=enemy(8, 9)), 0),
    ("in the air above a pit", scene([8, 8, 8, 8], edit=pit(7, 9)), 0),
    ("big, standing", scene([10] * 4, big=True), 0),
    ("big, enemy ahead", scene([10] * 4, big=True, edit=enemy(10, 9)), 1),
    ("big, rising", scene([10, 10, 9, 8], big=True), 1),
    ("big, falling", scene([7, 7, 8, 9], big=True), 0),
    ("big, just landed, enemy", scene([8, 8, 9, 10], big=True, edit=enemy(10, 9)), 0),
    ("on pipe top, first column", scene([8] * 4, edit=pipe(7, 2)), 0),
    ("on pipe top, last column (drop 2)", scene([8] * 4, edit=pipe(6, 2)), 1),
    ("stair down, drop 1", scene([9] * 4, edit=block(10, 7)), 0),
    ("stair up ahead", scene([10] * 4, edit=block(10, 8)), 1),
    ("rising under a block (head bump)", scene([10, 10, 9, 8], edit=block(7, 7)), 0),
    ("rising, screen scrolled (col 6 -> 7)", scene([10, 10, 10, 9], cols=[6, 6, 6, 7]), 1),
    ("falling, screen scrolled", scene([8, 8, 8, 9], cols=[7, 7, 7, 6]), 0),
    ("standing at col 3", scene([10] * 4, col=3), 0),
    ("enemy 2 ahead at col 3", scene([10] * 4, col=3, edit=enemy(10, 5)), 1),
    ("pit 1 ahead at col 4", scene([10] * 4, col=4, edit=pit(5, 6)), 1),
    ("pipe ahead at col 10", scene([10] * 4, col=10, edit=pipe(12, 4)), 1),
    ("stair top before pit (row 6)", scene([6] * 4, edit=both(lambda g: g.__setitem__((slice(7, 11), slice(6, 8)), 1),
                                                                 pit(8, 9))), 1),
    ("mario at row 0 falling", scene([0, 0, 0, 1]), 0),
    ("no mario (in a pit)", np.stack([ground()] * 4), 0),
]

maps = np.stack([c[1] for c in cases])
q, h = run(w, maps)
bad = 0
for (name, _, want), qq, hh in zip(cases, q, h):
    act = int(qq[1] > qq[0])
    flag = "ok " if act == want else "BAD"
    bad += act != want
    print(f"{flag} {name:42s} want {want} got {act}  q1-q0 {qq[1] - qq[0]:6.2f}  "
          f"R{hh[1]:.0f} F{hh[2]:.0f} G{hh[3]:.0f} T1 {hh[4]:.0f} T2 {hh[5]:.0f} T3 {hh[6]:.0f}")
print("failures:", bad)
