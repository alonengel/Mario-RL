"""Hand-made maps for the additions of build5.py."""
import sys

import numpy as np

from scenes import block, both, check, enemy, ground, load, pipe, pit, scene, stairs

w, names = load(sys.argv[1] if len(sys.argv) > 1 else "work/try5.npz")


def frames(spec):
    out = []
    for (r, c), es in spec:
        g = ground()
        for e in es:
            e(g)
        g[r, c] = 3
        out.append(g)
    return np.stack(out)


E = enemy
BR = lambda g: g.__setitem__((7, slice(9, 12)), 1)     # low bricks at columns 9-11
cases = [
    # F: Goomba on the bricks, Mario rises beside them (game 8 of the calls)
    ("rising (row 8), Goomba on bricks 2 up 2 ahead: release", frames([((10, 8), [BR, E(6, 11)]), ((10, 8), [BR, E(6, 11)]), ((9, 8), [BR, E(6, 10)]), ((8, 8), [BR, E(6, 10)])]), 0),
    ("rising (row 7), Goomba 1 up 1 ahead: release", frames([((10, 8), [BR, E(6, 10)]), ((9, 8), [BR, E(6, 10)]), ((8, 8), [BR, E(6, 10)]), ((7, 8), [BR, E(6, 9)])]), 0),
    ("rising (row 9), Goomba 3 up: hold", frames([((10, 8), [BR, E(6, 11)]), ((10, 8), [BR, E(6, 11)]), ((10, 8), [BR, E(6, 10)]), ((9, 8), [BR, E(6, 10)])]), 1),
    ("rising (row 8), Goomba 2 up but 3 ahead: hold", frames([((10, 8), [BR, E(6, 11)]), ((10, 8), [BR, E(6, 11)]), ((9, 8), [BR, E(6, 11)]), ((8, 8), [BR, E(6, 11)])]), 1),
    ("rising (row 8), Goomba 2 up behind: hold", frames([((10, 8), []), ((10, 8), []), ((9, 8), [E(6, 7)]), ((8, 8), [E(6, 7)])]), 1),
    ("rising over a ground Goomba (below-ahead): hold", frames([((10, 7), [E(10, 9)]), ((10, 7), [E(10, 9)]), ((9, 7), [E(10, 9)]), ((8, 7), [E(10, 8)])]), 1),
    ("standing, Goomba falling 1 up 2 ahead: jump", scene([10] * 4, edit=E(9, 9)), 1),
    ("standing, Goomba falling 1 up 1 ahead: jump", scene([10] * 4, edit=E(9, 8)), 1),
    ("standing under bricks with a Goomba on them: no jump", scene([10] * 4, col=8, edit=both(BR, E(6, 10))), 0),
    ("rising beside a wall with an enemy above-ahead: release", frames([((10, 7), [pipe(8, 4), E(7, 9)])] * 2 + [((9, 7), [pipe(8, 4), E(7, 9)]), ((8, 7), [pipe(8, 4), E(7, 9)])]), 0),
    # G: 3-wide pit 3 columns ahead
    ("jump 1st decision, 3-wide pit starts 3 ahead: release", scene([10, 10, 10, 9], edit=pit(10, 12)), 0),
    ("jump 2nd decision, 3-wide pit starts 3 ahead: release", scene([10, 10, 9, 8], edit=pit(10, 12)), 0),
    ("jump 1st decision, 2-wide pit starts 3 ahead: hold", scene([10, 10, 10, 9], edit=pit(10, 11)), 1),
    ("jump 1st decision, 3-wide pit starts 2 ahead: hold", scene([10, 10, 10, 9], edit=pit(9, 11)), 1),
    ("jump 1st decision, 3-wide pit starts 1 ahead (the pit jump): hold", scene([10, 10, 10, 9], edit=pit(8, 10)), 1),
    ("jump 3rd decision (row 7), 3-wide pit 3 ahead: hold", scene([10, 9, 8, 7], edit=pit(10, 12)), 1),
    ("standing, 3-wide pit 3 ahead: nothing", scene([10] * 4, edit=pit(10, 12)), 0),
    ("col 8: jump 1st decision, 3-wide pit 3 ahead: release", scene([10, 10, 10, 9], col=8, edit=pit(11, 13)), 0),
    # the split into "jump" and "hold" must not change anything
    ("standing, pipe 2 ahead", scene([10] * 4, edit=pipe(9, 2)), 1),
    ("just landed, enemy ahead", scene([8, 8, 9, 10], edit=E(10, 9)), 0),
    ("rising", scene([10, 10, 9, 8]), 1),
    ("falling", scene([7, 7, 8, 9]), 0),
]
sys.exit(1 if check(w, cases, names) else 0)
